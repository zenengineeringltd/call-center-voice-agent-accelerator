"""OOH inbound "press a key for a person" escape hatch.

While the AI out-of-hours line is being trialled, a caller can bail out to a
human at any time by pressing a key on their phone. This listens for that
keypress on the INBOUND call and blind-transfers the caller to a real operator
number, dropping the AI out of the call.

It is completely inert unless OOH_OPERATOR_NUMBER (and ACS_SOURCE_NUMBER) are
set, so leaving OOH_OPERATOR_NUMBER unset simply switches the feature off — a
clean on/off for the trial period.

Mechanism (all on the Call Automation callback side — the keypress is NOT visible
to the Voice Live media stream, so detecting it never interferes with the live
audio going to the AI):
  - on CallConnected we arm continuous DTMF recognition on the caller's leg;
  - each keypress arrives as a ContinuousDtmfRecognitionToneReceived callback on
    the same /acs/callbacks/<id> route;
  - on the operator key we transfer_call_to_participant(operator) — a BLIND
    transfer: ACS connects the caller straight to the operator and tears down the
    AI/media leg, which is exactly "caller bails out to a human".

Continuous DTMF recognition plays no prompt and does no speech, so — unlike the
outbound escalation's start_recognizing_media — it needs NO Cognitive Services
endpoint attached at answer time (none of the ACS error 8522 to worry about).

Env (Container App settings):
  OOH_OPERATOR_NUMBER   the human/operator destination, E.164 (+44…). UNSET = off.
  ACS_SOURCE_NUMBER     the ACS-owned number used as caller id for the transfer
                        leg (already set for the outbound escalation).
  OOH_OPERATOR_KEY      which key triggers it (default "0").

Written for azure-communication-callautomation 1.5.0.
"""

import logging
import os

from azure.communication.callautomation import PhoneNumberIdentifier

from .ooh_escalation import _e164, _tone_word

logger = logging.getLogger(__name__)

OPERATOR_NUMBER   = _e164(os.getenv("OOH_OPERATOR_NUMBER", ""))
ACS_SOURCE_NUMBER = os.getenv("ACS_SOURCE_NUMBER", "")
OPERATOR_KEY      = os.getenv("OOH_OPERATOR_KEY", "0")

# Inbound call state. One OOH call is handled at a time (mirrors ooh_recording /
# ooh_capture), but we still key by call_connection_id so a stray event for some
# other call is simply ignored rather than mis-handled.
_CALLER_BY_CCID: dict[str, str] = {}   # inbound ccid -> caller number (as given)
_TRANSFERRING: set[str] = set()        # ccids a transfer has already been fired for


def configured() -> bool:
    """True when the escape hatch is switched on (operator + source numbers set)."""
    return bool(OPERATOR_NUMBER and ACS_SOURCE_NUMBER)


def remember_caller(call_connection_id: str, caller_id: str) -> None:
    """Record the inbound caller's number at answer time so we can target DTMF
    recognition at their leg once the call connects."""
    if configured() and call_connection_id and caller_id:
        _CALLER_BY_CCID[call_connection_id] = caller_id


async def arm(acs_client, call_connection_id: str) -> None:
    """Arm continuous DTMF recognition on the caller's leg (called on
    CallConnected). Best-effort: never lets an error break call handling."""
    if not configured():
        return
    caller = _e164(_CALLER_BY_CCID.get(call_connection_id, ""))
    if not caller:
        # Withheld / non-PSTN caller — we can't target a leg, so the hatch just
        # isn't available on this call. The AI handles it as normal.
        logger.info("ooh operator hatch: no dialable caller number for %s — not armed",
                    call_connection_id)
        return
    try:
        conn = acs_client.get_call_connection(call_connection_id)
        await conn.start_continuous_dtmf_recognition(
            target_participant=PhoneNumberIdentifier(caller),
            operation_context="ooh-operator-hatch",
        )
        logger.info("ooh operator hatch: armed on %s (press %s for a person)",
                    call_connection_id, OPERATOR_KEY)
    except Exception as e:                            # noqa: BLE001
        logger.warning("ooh operator hatch: arming DTMF failed on %s: %s",
                       call_connection_id, e)


async def handle_callback_event(acs_client, event: dict) -> bool:
    """Own the tone + transfer-outcome callbacks for an inbound call we've armed.
    Returns True when it handled the event (caller should skip its own handling),
    False for anything that isn't ours so normal handling continues."""
    if not configured():
        return False
    data = event.get("data") or {}
    ccid = data.get("callConnectionId") or ""
    if not ccid or ccid not in _CALLER_BY_CCID:
        return False
    etype = (event.get("type") or "").split(".")[-1]

    if etype == "ContinuousDtmfRecognitionToneReceived":
        # The raw callback shape has varied across ACS versions — accept both the
        # nested toneInfo.tone and a flat tone field. Tones come as words ("zero").
        tone = str((data.get("toneInfo") or {}).get("tone") or data.get("tone") or "").lower()
        if tone in (OPERATOR_KEY, _tone_word(OPERATOR_KEY)) and ccid not in _TRANSFERRING:
            _TRANSFERRING.add(ccid)
            logger.info("ooh operator hatch: key %s pressed on %s — transferring to operator",
                        OPERATOR_KEY, ccid)
            try:
                conn = acs_client.get_call_connection(ccid)
                await conn.transfer_call_to_participant(
                    target_participant=PhoneNumberIdentifier(OPERATOR_NUMBER),
                    source_caller_id_number=PhoneNumberIdentifier(ACS_SOURCE_NUMBER),
                    operation_context="ooh-operator-hatch",
                )
            except Exception as e:                    # noqa: BLE001
                logger.warning("ooh operator hatch: transfer failed on %s: %s", ccid, e)
                _TRANSFERRING.discard(ccid)           # let them try again
        return True

    if etype == "CallTransferAccepted":
        logger.info("ooh operator hatch: transfer accepted on %s — caller handed to operator", ccid)
        _forget(ccid)
        return True

    if etype == "CallTransferFailed":
        info = data.get("resultInformation") or {}
        logger.warning("ooh operator hatch: transfer FAILED on %s code=%s subCode=%s message=%s",
                       ccid, info.get("code"), info.get("subCode"), info.get("message"))
        _TRANSFERRING.discard(ccid)                   # hatch stays armed; AI still on the call
        return True

    if etype == "CallDisconnected":
        _forget(ccid)
        return False                                  # let normal disconnect logging still run

    return False


def _forget(ccid: str) -> None:
    _CALLER_BY_CCID.pop(ccid, None)
    _TRANSFERRING.discard(ccid)
