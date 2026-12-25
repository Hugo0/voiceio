"""Interactive guided tour of voiceio features."""
from __future__ import annotations

import sys

from voiceio.hotkeys import combo
from voiceio.setup.speech import _get_or_load_model, _streaming_test
from voiceio.setup.ui import Spinner, _print_step, _rl_prompt
from voiceio.ui import BOLD, CYAN, DIM, GREEN, RESET, YELLOW


def _press_enter() -> None:
    try:
        input(_rl_prompt(f"\n  {DIM}Press Enter to continue...{RESET}"))
    except (EOFError, KeyboardInterrupt):
        print()
        sys.exit(0)


def _countdown(label: str, secs: int = 3) -> None:
    """Visual countdown before a recording starts."""
    import time
    sys.stdout.write(f"\n  {YELLOW}{label}{RESET} ")
    sys.stdout.flush()
    for i in range(secs, 0, -1):
        sys.stdout.write(f"{BOLD}{i}{RESET} ")
        sys.stdout.flush()
        time.sleep(1)
    sys.stdout.write("\n")
    sys.stdout.flush()


def run_demo() -> None:
    """Run the interactive demo tour."""
    from voiceio.config import load

    cfg = load()
    hotkey = combo.label(cfg.hotkey.key)

    # Check if TTS is available
    has_tts = False
    tts_engine = None
    if cfg.tts.enabled:
        from voiceio.tts import select as tts_select
        tts_engine = tts_select(cfg.tts)
        has_tts = tts_engine is not None

    total_steps = 5 if has_tts else 4
    step_num = 0

    print(f"""
{CYAN}{BOLD}
 ██████╗ ███████╗███╗   ███╗ ██████╗
 ██╔══██╗██╔════╝████╗ ████║██╔═══██╗
 ██║  ██║█████╗  ██╔████╔██║██║   ██║
 ██║  ██║██╔══╝  ██║╚██╔╝██║██║   ██║
 ██████╔╝███████╗██║ ╚═╝ ██║╚██████╔╝
 ╚═════╝ ╚══════╝╚═╝     ╚═╝ ╚═════╝
{RESET}{DIM}  interactive guided tour{RESET}
""")

    print(f"  {DIM}This tour walks you through voiceio's main features.{RESET}")
    print(f"  {DIM}Each step demonstrates a capability with live audio.{RESET}")

    # ── Step 1: Basic Dictation ──────────────────────────────────────
    step_num += 1
    _print_step(step_num, total_steps, "Basic Dictation")
    print(f"  {DIM}voiceio turns your speech into text at your cursor.{RESET}")
    print(f"  {DIM}Let's try it — say a sentence into your microphone.{RESET}\n")

    with Spinner("Loading the speech model...") as sp:
        model = _get_or_load_model(cfg.model.name)
        sp.ok("Model loaded")

    _countdown("Get ready to speak...")
    _streaming_test(model=model)

    print(f"\n  {DIM}In normal use, this text appears at your cursor in any app.{RESET}")
    print(f"  {DIM}Press {BOLD}{hotkey}{RESET}{DIM} to start/stop recording.{RESET}")
    _press_enter()

    # ── Step 2: Voice Commands ───────────────────────────────────────
    step_num += 1
    _print_step(step_num, total_steps, "Voice Commands")
    print(f"  {DIM}voiceio recognizes spoken commands mixed with dictation.{RESET}")
    print(f"  {DIM}Try saying something like:{RESET}\n")
    print(f"  {YELLOW}\"Hello comma new line how are you question mark\"{RESET}\n")

    commands_table = [
        ("new line / new paragraph", "insert line break"),
        ("period / comma / question mark", "insert punctuation"),
        ("open quote / close paren / dash", "brackets, quotes, dashes"),
        ("scratch that / undo that", "delete last phrase (destructive — opt-in)"),
        ("correct that", "flag last word for review"),
    ]
    print(f"  {BOLD}Available commands:{RESET}")
    for cmd, desc in commands_table:
        print(f"    {GREEN}{cmd}{RESET}  {DIM}— {desc}{RESET}")

    print(f"\n  {DIM}Now try it — say something with voice commands:{RESET}")
    _countdown("Get ready to speak...")
    _streaming_test(model=model)

    status = "enabled" if cfg.commands.enabled else "disabled"
    print(f"\n  {DIM}Voice commands are currently {BOLD}{status}{RESET}{DIM}. "
          f"Change in config or re-run 'voiceio setup'.{RESET}")
    _press_enter()

    # ── Step 3: Text-to-Speech (conditional) ─────────────────────────
    if has_tts:
        step_num += 1
        _print_step(step_num, total_steps, "Text-to-Speech")
        print(f"  {DIM}voiceio can also read text aloud.{RESET}")
        print(f"  {DIM}{combo.read_aloud(cfg.tts.hotkey)}{RESET}\n")
        print(f"  {DIM}Engine: {BOLD}{tts_engine.name}{RESET}")

        print(f"\n  {DIM}Let's play a demo sentence:{RESET}\n")
        demo_text = "Welcome to voiceio! Speech to text and text to speech, locally and instantly."

        with Spinner("Synthesizing...") as sp:
            try:
                from voiceio.tts.player import TTSPlayer
                audio, sample_rate = tts_engine.synthesize(
                    demo_text, cfg.tts.voice, cfg.tts.speed,
                )
                sp.ok("Playing audio")
                player = TTSPlayer()
                player.play(audio, sample_rate)
            except Exception as e:
                sp.fail(f"TTS failed: {e}")

        print(f"\n  {DIM}In normal use: {combo.read_aloud(cfg.tts.hotkey)}{RESET}")
        print(f"  {DIM}Press the hotkey again to cancel playback.{RESET}")
        _press_enter()

    # ── Step N: Corrections ──────────────────────────────────────────
    step_num += 1
    _print_step(step_num, total_steps, "Corrections & Learning")
    print(f"  {DIM}voiceio learns from your dictation to fix recurring mistakes.{RESET}\n")

    corrections_table = [
        (f"{CYAN}voiceio corrections add WRONG RIGHT{RESET}", "fix a word that keeps being misheard"),
        (f"{CYAN}voiceio vocab add TERM{RESET}", "teach it a name or jargon term"),
        (f"{CYAN}voiceio corrections flagged{RESET}", "review words flagged with \"correct that\""),
        (f"{CYAN}voiceio learn{RESET}", "fine-tune recognition on your own voice"),
    ]
    for cmd, desc in corrections_table:
        print(f"    {cmd}  {DIM}— {desc}{RESET}")

    print(f"\n  {DIM}During dictation, say {BOLD}\"correct that\"{RESET}{DIM} to flag a word.{RESET}")
    print(f"  {DIM}Corrections are applied to all future dictations automatically.{RESET}")
    _press_enter()

    # ── Step N: Cheat Sheet ──────────────────────────────────────────
    step_num += 1
    _print_step(step_num, total_steps, "What's Next")

    print(f"  {BOLD}Hotkeys:{RESET}")
    print(f"    {GREEN}{hotkey}{RESET}          toggle recording")
    if has_tts:
        print(f"    {GREEN}{combo.label(cfg.tts.hotkey)}{RESET}      "
              f"read {'copied' if combo.is_mac() else 'selected'} text aloud")

    print(f"\n  {BOLD}CLI commands:{RESET}")
    cli_commands = [
        ("voiceio run", "start dictation by hand"),
        ("voiceio setup", "interactive setup wizard"),
        ("voiceio doctor", "system health check"),
        ("voiceio doctor --live", "mic + transcription test"),
        ("voiceio corrections", "manage corrections"),
        ("voiceio history", "view transcription history"),
        ("voiceio service logs", "view daemon logs"),
        ("voiceio service", "manage autostart service"),
    ]
    for cmd, desc in cli_commands:
        print(f"    {CYAN}{cmd:<22}{RESET} {DIM}{desc}{RESET}")

    print(f"\n  {BOLD}Config:{RESET}")
    from voiceio.config import CONFIG_PATH
    print(f"    {DIM}{CONFIG_PATH}{RESET}")

    # Smart suggest: voiceio vocab suggest
    from voiceio.config import HISTORY_PATH
    history_count = 0
    if HISTORY_PATH.exists():
        try:
            lines = HISTORY_PATH.read_text(encoding="utf-8").splitlines()
            history_count = sum(1 for ln in lines if ln.strip())
        except OSError:
            pass

    print(f"\n{GREEN}{'━' * 50}{RESET}")
    print(f"{BOLD}  Tour complete!{RESET} You're ready to use voiceio.")
    print(f"  Press {BOLD}{hotkey}{RESET} in any app to start dictating.")
    if history_count >= 20:
        print(f"\n  {CYAN}Tip:{RESET} You have {history_count} dictation entries.")
        print(f"  Run {BOLD}voiceio vocab suggest{RESET} to find names it keeps mishearing.")
    else:
        print(f"\n  {DIM}After a few dictations, run {BOLD}voiceio vocab suggest{RESET}{DIM} to")
        print(f"  find and fix words it keeps mishearing.{RESET}")
    print(f"{GREEN}{'━' * 50}{RESET}\n")
