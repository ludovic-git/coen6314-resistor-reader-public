#!/usr/bin/env python3
# Comments translated from French and rewritten with an AI assistant for the submission.
"""Virtual Bluetooth selfie button: the Surface presents itself to the iPhone as a
Bluetooth LE keyboard (HID over GATT) that only sends "volume +". The iPhone Camera
app takes a photo at each "volume +".

Usage:
    python3 code/ble_shutter.py
Then, on the iPhone: Settings > Bluetooth > "Declencheur photo".

Trigger:
  - Enter key in the script's terminal;
  - or from another program: send "press" on the UNIX socket
    $XDG_RUNTIME_DIR/ble_shutter.sock (answer "ok" or "err ...").

While the script runs it accepts pairing without a code (NoInputNoOutput agent);
it hands control back to GNOME when it quits.
"""
import os
import socket
import sys

import dbus
import dbus.exceptions
import dbus.mainloop.glib
import dbus.service
from gi.repository import GLib

BLUEZ = "org.bluez"
ADAPTER_PATH = "/org/bluez/hci0"
DBUS_OM = "org.freedesktop.DBus.ObjectManager"
DBUS_PROP = "org.freedesktop.DBus.Properties"
GATT_SERVICE = "org.bluez.GattService1"
GATT_CHRC = "org.bluez.GattCharacteristic1"
GATT_DESC = "org.bluez.GattDescriptor1"
ADV_IFACE = "org.bluez.LEAdvertisement1"
AGENT_IFACE = "org.bluez.Agent1"

NAME = "Declencheur photo"
SOCK_PATH = os.path.join(os.environ.get("XDG_RUNTIME_DIR", "/tmp"), "ble_shutter.sock")

# Consumer Control, report 1: bit 0 = Volume +, bit 1 = Volume -.
REPORT_MAP = bytes([
    0x05, 0x0C,        # Usage Page (Consumer)
    0x09, 0x01,        # Usage (Consumer Control)
    0xA1, 0x01,        # Collection (Application)
    0x85, 0x01,        #   Report ID (1)
    0x15, 0x00,        #   Logical Minimum (0)
    0x25, 0x01,        #   Logical Maximum (1)
    0x75, 0x01,        #   Report Size (1)
    0x95, 0x02,        #   Report Count (2)
    0x09, 0xE9,        #   Usage (Volume Increment)
    0x09, 0xEA,        #   Usage (Volume Decrement)
    0x81, 0x02,        #   Input (Data, Var, Abs)
    0x95, 0x06,        #   Report Count (6)
    0x81, 0x03,        #   Input (Const): padding
    0xC0,              # End Collection
])


def to_bytes(values):
    return dbus.Array([dbus.Byte(v) for v in values], signature="y")


class InvalidArgs(dbus.exceptions.DBusException):
    _dbus_error_name = "org.freedesktop.DBus.Error.InvalidArgs"


class NotSupported(dbus.exceptions.DBusException):
    _dbus_error_name = "org.bluez.Error.NotSupported"


# ---------------------------------------------------------------- GATT

class Application(dbus.service.Object):
    def __init__(self, bus):
        self.path = "/shutter"
        self.services = []
        super().__init__(bus, self.path)

    def add(self, service):
        self.services.append(service)

    @dbus.service.method(DBUS_OM, out_signature="a{oa{sa{sv}}}")
    def GetManagedObjects(self):
        out = {}
        for s in self.services:
            out[s.get_path()] = s.props()
            for c in s.chrcs:
                out[c.get_path()] = c.props()
                for d in c.descs:
                    out[d.get_path()] = d.props()
        return out


class Service(dbus.service.Object):
    def __init__(self, bus, index, uuid):
        self.path = f"/shutter/service{index}"
        self.uuid = uuid
        self.chrcs = []
        super().__init__(bus, self.path)

    def get_path(self):
        return dbus.ObjectPath(self.path)

    def add(self, chrc):
        self.chrcs.append(chrc)
        return chrc

    def props(self):
        return {GATT_SERVICE: {
            "UUID": self.uuid, "Primary": True,
            "Characteristics": dbus.Array([c.get_path() for c in self.chrcs], signature="o"),
        }}

    @dbus.service.method(DBUS_PROP, in_signature="s", out_signature="a{sv}")
    def GetAll(self, interface):
        if interface != GATT_SERVICE:
            raise InvalidArgs()
        return self.props()[GATT_SERVICE]


class Characteristic(dbus.service.Object):
    def __init__(self, bus, service, index, uuid, flags, value=b""):
        self.path = f"{service.path}/char{index}"
        self.service = service
        self.uuid = uuid
        self.flags = flags
        self.value = bytes(value)
        self.descs = []
        self.notifying = False
        super().__init__(bus, self.path)

    def get_path(self):
        return dbus.ObjectPath(self.path)

    def props(self):
        return {GATT_CHRC: {
            "Service": self.service.get_path(), "UUID": self.uuid,
            "Flags": dbus.Array(self.flags, signature="s"),
            "Descriptors": dbus.Array([d.get_path() for d in self.descs], signature="o"),
        }}

    @dbus.service.method(DBUS_PROP, in_signature="s", out_signature="a{sv}")
    def GetAll(self, interface):
        if interface != GATT_CHRC:
            raise InvalidArgs()
        return self.props()[GATT_CHRC]

    @dbus.service.method(GATT_CHRC, in_signature="a{sv}", out_signature="ay")
    def ReadValue(self, options):
        return to_bytes(self.value)

    @dbus.service.method(GATT_CHRC, in_signature="aya{sv}")
    def WriteValue(self, value, options):
        if not any("write" in f for f in self.flags):
            raise NotSupported()
        self.value = bytes(value)

    @dbus.service.method(GATT_CHRC)
    def StartNotify(self):
        self.notifying = True
        log(f"iPhone abonné à {self.uuid[4:8]}")

    @dbus.service.method(GATT_CHRC)
    def StopNotify(self):
        self.notifying = False

    @dbus.service.signal(DBUS_PROP, signature="sa{sv}as")
    def PropertiesChanged(self, interface, changed, invalidated):
        pass

    def notify(self, value):
        # Always sent: BlueZ only delivers it to subscribed devices, including an iPhone
        # already paired that reconnects without subscribing again (no StartNotify).
        self.value = bytes(value)
        self.PropertiesChanged(GATT_CHRC, {"Value": to_bytes(self.value)}, [])


class Descriptor(dbus.service.Object):
    def __init__(self, bus, chrc, index, uuid, flags, value):
        self.path = f"{chrc.path}/desc{index}"
        self.chrc = chrc
        self.uuid = uuid
        self.flags = flags
        self.value = bytes(value)
        super().__init__(bus, self.path)
        chrc.descs.append(self)

    def get_path(self):
        return dbus.ObjectPath(self.path)

    def props(self):
        return {GATT_DESC: {
            "Characteristic": self.chrc.get_path(), "UUID": self.uuid,
            "Flags": dbus.Array(self.flags, signature="s"),
        }}

    @dbus.service.method(DBUS_PROP, in_signature="s", out_signature="a{sv}")
    def GetAll(self, interface):
        if interface != GATT_DESC:
            raise InvalidArgs()
        return self.props()[GATT_DESC]

    @dbus.service.method(GATT_DESC, in_signature="a{sv}", out_signature="ay")
    def ReadValue(self, options):
        return to_bytes(self.value)


def uuid16(short):
    return f"0000{short}-0000-1000-8000-00805f9b34fb"


def build_app(bus):
    app = Application(bus)

    # Device Information
    dis = Service(bus, 0, uuid16("180a"))
    dis.add(Characteristic(bus, dis, 0, uuid16("2a29"), ["read"], b"COEN6314"))
    # PnP ID: USB source, vendor 0x1d6b (Linux Foundation), product 0x0246, version 1.0
    dis.add(Characteristic(bus, dis, 1, uuid16("2a50"), ["read"],
                           bytes([0x02, 0x6B, 0x1D, 0x46, 0x02, 0x00, 0x01])))
    app.add(dis)

    # Battery
    bas = Service(bus, 1, uuid16("180f"))
    bas.add(Characteristic(bus, bas, 0, uuid16("2a19"), ["read", "notify"], bytes([100])))
    app.add(bas)

    # HID
    hid = Service(bus, 2, uuid16("1812"))
    hid.add(Characteristic(bus, hid, 0, uuid16("2a4a"), ["read"],
                           bytes([0x11, 0x01, 0x00, 0x02])))           # HID Information
    hid.add(Characteristic(bus, hid, 1, uuid16("2a4b"), ["read", "encrypt-read"], REPORT_MAP))
    hid.add(Characteristic(bus, hid, 2, uuid16("2a4c"), ["write-without-response"], b"\x00"))
    hid.add(Characteristic(bus, hid, 3, uuid16("2a4e"),
                           ["read", "write-without-response"], b"\x01"))  # Protocol Mode
    report = hid.add(Characteristic(bus, hid, 4, uuid16("2a4d"),
                                    ["read", "notify", "encrypt-read"], b"\x00"))
    Descriptor(bus, report, 0, uuid16("2908"), ["read"], bytes([0x01, 0x01]))  # ID 1, input
    app.add(hid)
    return app, report


# ---------------------------------------------------------- LE advertisement

class Advertisement(dbus.service.Object):
    def __init__(self, bus):
        self.path = "/shutter/adv0"
        super().__init__(bus, self.path)

    def props(self):
        return {
            "Type": "peripheral",
            "ServiceUUIDs": dbus.Array([uuid16("1812")], signature="s"),
            "Appearance": dbus.UInt16(0x03C1),   # keyboard
            "LocalName": NAME,
            "Discoverable": True,
        }

    @dbus.service.method(DBUS_PROP, in_signature="s", out_signature="a{sv}")
    def GetAll(self, interface):
        if interface != ADV_IFACE:
            raise InvalidArgs()
        return self.props()

    @dbus.service.method(ADV_IFACE)
    def Release(self):
        log("annonce Bluetooth arrêtée par BlueZ")


# ------------------------------------------------------- pairing agent

class Agent(dbus.service.Object):
    def __init__(self, bus):
        self.bus = bus
        self.path = "/shutter/agent"
        super().__init__(bus, self.path)

    def trust(self, device):
        props = dbus.Interface(self.bus.get_object(BLUEZ, device), DBUS_PROP)
        props.Set("org.bluez.Device1", "Trusted", True)

    @dbus.service.method(AGENT_IFACE)
    def Release(self):
        pass

    @dbus.service.method(AGENT_IFACE, in_signature="ou")
    def RequestConfirmation(self, device, passkey):
        log(f"appairage accepté ({passkey:06d})")
        self.trust(device)

    @dbus.service.method(AGENT_IFACE, in_signature="o")
    def RequestAuthorization(self, device):
        log("appairage accepté")
        self.trust(device)

    @dbus.service.method(AGENT_IFACE, in_signature="os")
    def AuthorizeService(self, device, uuid):
        pass

    @dbus.service.method(AGENT_IFACE, in_signature="ouq")
    def DisplayPasskey(self, device, passkey, entered):
        log(f"code affiché : {passkey:06d}")

    @dbus.service.method(AGENT_IFACE)
    def Cancel(self):
        log("appairage annulé")


# ----------------------------------------------------------- trigger

def log(msg):
    print(f"[ble_shutter] {msg}", flush=True)


class Shutter:
    def __init__(self, report):
        self.report = report
        self.phones = set()  # phones connected over Bluetooth (D-Bus paths)

    def status(self):
        # Only the key subscription counts: a classic "phone" connection
        # (audio, tethering) does not carry volume +.
        if self.report.notifying:
            return "ok"
        if self.phones:
            return "err iPhone connecté mais pas abonné (Réglages > Bluetooth > Declencheur photo)"
        return "err iPhone non connecté (ouvrir Réglages > Bluetooth sur l'iPhone)"

    def press(self, key="up"):
        if not self.status().startswith("ok"):
            return self.status()
        self.report.notify(b"\x01" if key == "up" else b"\x02")  # volume + or - pressed
        GLib.timeout_add(60, lambda: self.report.notify(b"\x00") and False)  # released
        return "ok"


def serve_socket(shutter):
    if os.path.exists(SOCK_PATH):
        probe = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        try:
            probe.connect(SOCK_PATH)
            sys.exit("Un déclencheur tourne déjà (un seul à la fois).")
        except (ConnectionRefusedError, FileNotFoundError):
            os.unlink(SOCK_PATH)  # left over by a shutter that was killed
        finally:
            probe.close()
    srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    srv.bind(SOCK_PATH)
    os.chmod(SOCK_PATH, 0o600)
    srv.listen(4)

    def on_client(src, cond):
        conn, _ = srv.accept()
        with conn:
            cmd = conn.recv(64).decode(errors="replace").strip()
            if cmd == "press":
                reply = shutter.press("up")
            elif cmd == "press-down":
                reply = shutter.press("down")
            elif cmd == "status":
                reply = "ok" if shutter.status().startswith("ok") else shutter.status()
            else:
                reply = "err commande inconnue"
            try:
                conn.sendall((reply + "\n").encode())
            except OSError:
                pass  # the client already left (e.g. a 2nd shutter checking whether the socket is taken)
        return True  # keep listening whatever happens

    GLib.io_add_watch(srv.fileno(), GLib.IO_IN, on_client)
    return srv


def main():
    dbus.mainloop.glib.DBusGMainLoop(set_as_default=True)
    bus = dbus.SystemBus()
    adapter_obj = bus.get_object(BLUEZ, ADAPTER_PATH)
    adapter_props = dbus.Interface(adapter_obj, DBUS_PROP)
    if not adapter_props.Get("org.bluez.Adapter1", "Powered"):
        sys.exit("Le Bluetooth de l'ordinateur est éteint : l'allumer dans les Paramètres.")

    # Invisible over classic Bluetooth: otherwise the iPhone pairs with the Surface as a
    # computer (audio, tethering) instead of the shutter (seen on 2026-12-10).
    adapter_props.Set("org.bluez.Adapter1", "Discoverable", False)

    app, report = build_app(bus)
    adv = Advertisement(bus)
    agent = Agent(bus)
    shutter = Shutter(report)
    loop = GLib.MainLoop()

    agent_mgr = dbus.Interface(bus.get_object(BLUEZ, "/org/bluez"), "org.bluez.AgentManager1")
    agent_mgr.RegisterAgent(agent.path, "NoInputNoOutput")
    agent_mgr.RequestDefaultAgent(agent.path)

    def fail(err):
        log(f"échec : {err}")
        loop.quit()

    dbus.Interface(adapter_obj, "org.bluez.GattManager1").RegisterApplication(
        app.path, {}, reply_handler=lambda: log("service HID prêt"), error_handler=fail)
    dbus.Interface(adapter_obj, "org.bluez.LEAdvertisingManager1").RegisterAdvertisement(
        adv.path, {}, reply_handler=lambda: log(f"visible sous « {NAME} »"), error_handler=fail)

    srv = serve_socket(shutter)

    def on_device_change(interface, changed, invalidated, path=None):
        if interface == "org.bluez.Device1" and "Connected" in changed:
            try:
                props = dbus.Interface(bus.get_object(BLUEZ, path), DBUS_PROP)
                name = props.Get("org.bluez.Device1", "Alias")
                icon = props.Get("org.bluez.Device1", "Icon")
            except dbus.exceptions.DBusException:
                name, icon = path, ""
            if icon == "phone":
                (shutter.phones.add if changed["Connected"] else shutter.phones.discard)(path)
            log(f"{name} {'connecté' if changed['Connected'] else 'déconnecté'}")

    bus.add_signal_receiver(on_device_change, dbus_interface=DBUS_PROP,
                            signal_name="PropertiesChanged", path_keyword="path")
    objects = dbus.Interface(bus.get_object(BLUEZ, "/"), DBUS_OM).GetManagedObjects()
    for path, interfaces in objects.items():  # phone already connected at start
        device = interfaces.get("org.bluez.Device1", {})
        if device.get("Connected") and device.get("Icon") == "phone":
            shutter.phones.add(path)

    def on_stdin(src, cond):
        line = sys.stdin.readline()
        if not line:
            return False
        log(shutter.press("down" if line.strip() == "-" else "up"))
        return True

    if sys.stdin.isatty():
        GLib.io_add_watch(sys.stdin.fileno(), GLib.IO_IN, on_stdin)
        log("Entrée = volume + ; « - » puis Entrée = volume - ; Ctrl+C pour quitter")

    for sig in (1, 15):  # SIGHUP (tab closed), SIGTERM: quit cleanly
        GLib.unix_signal_add(GLib.PRIORITY_DEFAULT, sig, lambda *a: loop.quit() or False)

    try:
        loop.run()
    except KeyboardInterrupt:
        pass
    finally:
        srv.close()
        if os.path.exists(SOCK_PATH):
            os.unlink(SOCK_PATH)
        for call in (
            lambda: dbus.Interface(adapter_obj, "org.bluez.LEAdvertisingManager1").UnregisterAdvertisement(adv.path),
            lambda: dbus.Interface(adapter_obj, "org.bluez.GattManager1").UnregisterApplication(app.path),
            lambda: agent_mgr.UnregisterAgent(agent.path),
        ):
            try:
                call()
            except dbus.exceptions.DBusException:
                pass
        log("arrêté")


if __name__ == "__main__":
    main()
