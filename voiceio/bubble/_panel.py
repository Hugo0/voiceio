#!/usr/bin/env python3
"""The recording bubble's own process: an AppKit panel on its main thread.

Spawned by ``voiceio.bubble``, which writes one command per line on stdin:

    recording        pulsing dot: voiceio is listening
    processing       spinner: the final decode is running
    idle             hide
    text <words>     the words recognized so far, truncated from the left
    quit             exit; so does EOF (the daemon is gone)

The panel must never take focus or keyboard input: voiceio pastes into the
focused app, so a focus steal would send the text to the wrong place. It is a
non-activating, borderless NSPanel that ignores the mouse, shown with
orderFrontRegardless by an accessory app (no Dock icon, not in the app
switcher).

Never print or log the text: it is what the user said. Imports only the
standard library and pyobjc, and AppKit only inside functions.
"""
from __future__ import annotations

import signal
import sys
import threading

HEIGHT = 34.0
PAD = 14.0
DOT = 9.0
SPINNER = 16.0
GAP = 9.0
MIN_WIDTH = 100.0
MAX_WIDTH = 520.0
BOTTOM_MARGIN = 24.0   # above the Dock (the bottom of the screen's visible frame)
FONT_SIZE = 13.0
PLACEHOLDER = {"recording": "Listening…", "processing": "Transcribing…"}


def parse(line: str) -> tuple[str, str]:
    """One protocol line -> (command, argument)."""
    command, _, argument = line.rstrip("\r\n").partition(" ")
    return command, argument


class Bubble:
    """The pill and its states. Main thread only."""

    def __init__(self) -> None:
        import AppKit

        self._ak = AppKit
        self.state = "idle"
        self.text = ""
        frame = ((0.0, 0.0), (MIN_WIDTH, HEIGHT))

        panel = AppKit.NSPanel.alloc().initWithContentRect_styleMask_backing_defer_(
            frame,
            AppKit.NSWindowStyleMaskBorderless | AppKit.NSWindowStyleMaskNonactivatingPanel,
            AppKit.NSBackingStoreBuffered,
            False,
        )
        panel.setOpaque_(False)
        panel.setBackgroundColor_(AppKit.NSColor.clearColor())
        panel.setHasShadow_(True)
        panel.setIgnoresMouseEvents_(True)
        # Not setFloatingPanel_: it resets the level to NSFloatingWindowLevel.
        panel.setLevel_(AppKit.NSStatusWindowLevel)
        panel.setCollectionBehavior_(
            AppKit.NSWindowCollectionBehaviorCanJoinAllSpaces
            | AppKit.NSWindowCollectionBehaviorFullScreenAuxiliary
            | AppKit.NSWindowCollectionBehaviorStationary
            | AppKit.NSWindowCollectionBehaviorIgnoresCycle
        )
        panel.setHidesOnDeactivate_(False)   # this app is never active
        panel.setBecomesKeyOnlyIfNeeded_(True)
        panel.setReleasedWhenClosed_(False)
        panel.setAppearance_(AppKit.NSAppearance.appearanceNamed_(AppKit.NSAppearanceNameDarkAqua))

        root = AppKit.NSView.alloc().initWithFrame_(frame)
        panel.setContentView_(root)

        pill = AppKit.NSBox.alloc().initWithFrame_(frame)
        pill.setBoxType_(AppKit.NSBoxCustom)
        pill.setTitlePosition_(AppKit.NSNoTitle)
        pill.setContentViewMargins_((0.0, 0.0))
        pill.setCornerRadius_(HEIGHT / 2)
        pill.setFillColor_(AppKit.NSColor.colorWithWhite_alpha_(0.10, 0.86))
        pill.setBorderColor_(AppKit.NSColor.colorWithWhite_alpha_(1.0, 0.14))
        pill.setBorderWidth_(0.5)
        root.addSubview_(pill)

        dot = AppKit.NSBox.alloc().initWithFrame_(((PAD, (HEIGHT - DOT) / 2), (DOT, DOT)))
        dot.setBoxType_(AppKit.NSBoxCustom)
        dot.setTitlePosition_(AppKit.NSNoTitle)
        dot.setCornerRadius_(DOT / 2)
        dot.setBorderWidth_(0.0)
        dot.setFillColor_(AppKit.NSColor.systemRedColor())
        dot.setWantsLayer_(True)
        root.addSubview_(dot)

        centre = PAD + DOT / 2
        spinner = AppKit.NSProgressIndicator.alloc().initWithFrame_(
            ((centre - SPINNER / 2, (HEIGHT - SPINNER) / 2), (SPINNER, SPINNER)))
        spinner.setStyle_(AppKit.NSProgressIndicatorStyleSpinning)
        spinner.setControlSize_(AppKit.NSControlSizeSmall)
        spinner.setIndeterminate_(True)
        spinner.setDisplayedWhenStopped_(False)
        root.addSubview_(spinner)

        label = AppKit.NSTextField.labelWithString_("")
        label.setFont_(AppKit.NSFont.systemFontOfSize_weight_(FONT_SIZE, AppKit.NSFontWeightMedium))
        label.setLineBreakMode_(AppKit.NSLineBreakByTruncatingHead)
        label.setMaximumNumberOfLines_(1)
        root.addSubview_(label)

        self.panel, self.root, self._pill = panel, root, pill
        self._dot, self._spinner, self._label = dot, spinner, label
        self._screen = None

    # ── commands ────────────────────────────────────────────────────────

    def handle(self, command: str, argument: str) -> None:
        if command == "text":
            self.text = argument
            if self.state != "idle":
                self.render()
        elif command in ("recording", "processing"):
            self.state = command
            self.render()
            self._order_front()
        elif command == "idle":
            self.state = "idle"
            self.panel.orderOut_(None)
            self._spinner.stopAnimation_(None)
            self._dot.layer().removeAllAnimations()

    # ── drawing ─────────────────────────────────────────────────────────

    def render(self) -> None:
        """Put the current state and text into the views and size the pill."""
        ak = self._ak
        recording = self.state == "recording"
        self._dot.setHidden_(not recording)
        if recording:
            self._pulse()
            self._spinner.stopAnimation_(None)
        else:
            self._dot.layer().removeAllAnimations()
            self._spinner.startAnimation_(None)

        words = self.text or PLACEHOLDER.get(self.state, "")
        bright = recording and bool(self.text)
        self._label.setStringValue_(words)
        self._label.setTextColor_(ak.NSColor.colorWithWhite_alpha_(1.0, 0.92 if bright else 0.6))

        text_x = PAD + DOT + GAP
        text_width = self._label.attributedStringValue().size().width + 4
        width = min(MAX_WIDTH, max(MIN_WIDTH, text_x + text_width + PAD))
        label_height = self._label.fittingSize().height
        self._label.setFrame_(((text_x, round((HEIGHT - label_height) / 2)),
                               (width - text_x - PAD, label_height)))
        self._pill.setFrame_(((0.0, 0.0), (width, HEIGHT)))
        self.root.setFrame_(((0.0, 0.0), (width, HEIGHT)))
        if self.panel.frame().size.width != width:
            self.panel.setFrame_display_(self._frame(width), True)
            self.panel.invalidateShadow()

    def _pulse(self) -> None:
        import Quartz

        layer = self._dot.layer()
        if layer.animationForKey_("pulse") is not None:
            return
        anim = Quartz.CABasicAnimation.animationWithKeyPath_("opacity")
        anim.setFromValue_(1.0)
        anim.setToValue_(0.25)
        anim.setDuration_(0.75)
        anim.setAutoreverses_(True)
        anim.setRepeatCount_(float("inf"))
        anim.setTimingFunction_(Quartz.CAMediaTimingFunction.functionWithName_(
            Quartz.kCAMediaTimingFunctionEaseInEaseOut))
        layer.addAnimation_forKey_(anim, "pulse")

    # ── placement ───────────────────────────────────────────────────────

    def _order_front(self) -> None:
        if not self.panel.isVisible():
            # The active screen at each appearance: where the user works now.
            ak = self._ak
            self._screen = ak.NSScreen.mainScreen() or ak.NSScreen.screens()[0]
            self.panel.setFrame_display_(self._frame(self.panel.frame().size.width), False)
        self.panel.orderFrontRegardless()

    def _frame(self, width: float):
        """Bottom centre of the active screen, above the Dock."""
        screen = self._screen or self._ak.NSScreen.mainScreen()
        if screen is None:
            return ((0.0, 0.0), (width, HEIGHT))
        visible = screen.visibleFrame()
        x = visible.origin.x + (visible.size.width - width) / 2
        return ((round(x), visible.origin.y + BOTTOM_MARGIN), (width, HEIGHT))


def main() -> None:
    # Ctrl-C in the daemon's terminal reaches this process too. Its
    # KeyboardInterrupt would go off in the next AppKit callback, the quit,
    # where AppKit swallows it: the helper never exits and the daemon's
    # shutdown waits for it. The daemon says when to go (quit, or EOF).
    signal.signal(signal.SIGINT, signal.SIG_IGN)

    import AppKit
    from PyObjCTools import AppHelper

    app = AppKit.NSApplication.sharedApplication()
    app.setActivationPolicy_(AppKit.NSApplicationActivationPolicyAccessory)
    bubble = Bubble()

    def handle(command: str, argument: str) -> None:
        try:
            bubble.handle(command, argument)
        except Exception as e:   # the type only: a message could quote the text
            print(f"bubble: {type(e).__name__} on {command!r}", file=sys.stderr, flush=True)

    def read_commands() -> None:
        for raw in sys.stdin.buffer:
            command, argument = parse(raw.decode("utf-8", errors="replace"))
            if command == "quit":
                break
            AppHelper.callAfter(handle, command, argument)
        AppHelper.callAfter(app.terminate_, None)

    threading.Thread(target=read_commands, daemon=True, name="bubble-commands").start()
    app.run()


if __name__ == "__main__":
    main()
