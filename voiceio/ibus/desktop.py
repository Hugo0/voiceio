"""Which app has focus on GNOME and KDE, whose Wayland sessions tell no client.

Runs inside the IBus engine process, the one part of voiceio with GObject
bindings, when the daemon asks (`app?` on the engine's socket). KDE: a
three-line KWin script reports the active window back over D-Bus. Elsewhere:
the accessibility bus, where every GTK app lists its windows and marks the
active one; other toolkits only join it while assistive technology is on.

An app name and a window title are all that is read. Nothing is kept.
"""
from __future__ import annotations

import os
import tempfile

from gi.repository import Gio, GLib

_NODE = "org.a11y.atspi.Accessible"
_ACTIVE = 1 << 1   # ATSPI_STATE_ACTIVE
_REPORT = "org.voiceio.Focus"
_KWIN_SCRIPT = """\
const w = workspace.activeWindow || workspace.activeClient;
callDBus("%s", "/", "org.voiceio.Focus", "Report",
         w ? String(w.resourceClass) : "", w ? String(w.caption) : "");
"""


def focused(timeout: float) -> tuple[str, str]:
    """(app, window title), or ("", "") when unknown. Blocks for at most about
    `timeout`: call it from a thread of its own. May raise GLib.Error."""
    context = GLib.MainContext.new()
    context.push_thread_default()   # the replies are handled here, not on the engine's loop
    loop = GLib.MainLoop.new(context, False)
    found: list[tuple[str, str]] = []

    def done(app: str, title: str) -> None:
        found.append((app, title))
        loop.quit()

    expiry = GLib.timeout_source_new(int(timeout * 1000))
    expiry.set_callback(lambda *_: loop.quit())
    expiry.attach(context)
    ask = _ask_kwin if "KDE" in os.environ.get("XDG_CURRENT_DESKTOP", "") else _ask_accessibility
    try:
        cleanup = ask(done, int(timeout * 1000))
        loop.run()
        cleanup()
    finally:
        expiry.destroy()
        context.pop_thread_default()
    return found[0] if found else ("", "")


def _ask_accessibility(done, ms: int):
    """All apps are asked at once, so a hung one costs nothing but itself."""
    session = Gio.bus_get_sync(Gio.BusType.SESSION, None)
    address = session.call_sync("org.a11y.Bus", "/org/a11y/bus", "org.a11y.Bus", "GetAddress",
                                None, None, Gio.DBusCallFlags.NONE, ms, None).unpack()[0]
    bus = Gio.DBusConnection.new_for_address_sync(
        address, Gio.DBusConnectionFlags.AUTHENTICATION_CLIENT
        | Gio.DBusConnectionFlags.MESSAGE_BUS_CONNECTION, None, None)

    def ask(node, method, then, interface=_NODE, args=None) -> None:
        def reply(_bus, result) -> None:
            try:
                answer = bus.call_finish(result).unpack()[0]
            except GLib.Error:   # an app that left, or is stuck
                return
            then(answer)
        bus.call(*node, interface, method, args, None, Gio.DBusCallFlags.NONE, ms, None, reply)

    def name(node, then) -> None:
        ask(node, "Get", then, "org.freedesktop.DBus.Properties",
            GLib.Variant("(ss)", (_NODE, "Name")))

    def look_at(app) -> None:
        def window(node) -> None:
            ask(node, "GetState", lambda states: states and states[0] & _ACTIVE and name(
                app, lambda app_name: name(node, lambda title: done(app_name, title))))
        ask(app, "GetChildren", lambda windows: [window(w) for w in windows])

    ask(("org.a11y.atspi.Registry", "/org/a11y/atspi/accessible/root"), "GetChildren",
        lambda apps: [look_at(app) for app in apps])
    return lambda: bus.close_sync(None)


def _ask_kwin(done, ms: int):
    bus = Gio.bus_get_sync(Gio.BusType.SESSION, None)
    interface = Gio.DBusNodeInfo.new_for_xml(
        f'<node><interface name="{_REPORT}"><method name="Report">'
        '<arg type="s" direction="in"/><arg type="s" direction="in"/>'
        '</method></interface></node>').interfaces[0]

    def report(_bus, _sender, _path, _iface, _method, args, invocation) -> None:
        invocation.return_value(None)
        done(*args.unpack())

    registered = bus.register_object("/", interface, report, None, None)

    def scripting(path, iface, method, args=None):
        return bus.call_sync("org.kde.KWin", path, iface, method, args, None,
                             Gio.DBusCallFlags.NONE, ms, None)

    with tempfile.NamedTemporaryFile("w", suffix=".js", delete=False) as script:
        script.write(_KWIN_SCRIPT % bus.get_unique_name())
    name = GLib.Variant("(s)", ("voiceio-focus",))

    def cleanup() -> None:
        bus.unregister_object(registered)
        os.unlink(script.name)
        scripting("/Scripting", "org.kde.kwin.Scripting", "unloadScript", name)

    try:
        number = scripting("/Scripting", "org.kde.kwin.Scripting", "loadScript",
                           GLib.Variant("(ss)", (script.name, "voiceio-focus"))).unpack()[0]
        try:
            scripting(f"/Scripting/Script{number}", "org.kde.kwin.Script", "run")
        except GLib.Error:   # Plasma 5
            scripting(f"/{number}", "org.kde.kwin.Script", "run")
    except GLib.Error:
        cleanup()
        raise
    return cleanup
