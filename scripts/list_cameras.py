"""List Windows DirectShow camera names in OpenCV CAP_DSHOW index order."""
import ctypes as c
import json
import uuid


class GUID(c.Structure):
    _fields_ = [("data", c.c_ubyte * 16)]

    def __init__(self, value):
        super().__init__()
        self.data[:] = uuid.UUID(value).bytes_le


def method(ptr, index, result, *args):
    table = c.cast(ptr, c.POINTER(c.POINTER(c.c_void_p))).contents
    return c.WINFUNCTYPE(result, c.c_void_p, *args)(table[index])


def release(ptr):
    if ptr:
        method(ptr, 2, c.c_ulong)(ptr)


def main():
    ole = c.OleDLL("ole32")
    automation = c.OleDLL("oleaut32")
    ole.CoInitialize(None)
    dev = c.c_void_p()
    enum = c.c_void_p()
    rows = []
    try:
        clsid = GUID("62BE5D10-60EB-11D0-BD3B-00A0C911CE86")
        iid = GUID("29840822-5B84-11D0-BD3B-00A0C911CE86")
        category = GUID("860BB310-5D01-11D0-BD3B-00A0C911CE86")
        bag_iid = GUID("55272A00-42CB-11CE-8135-00AA004BB851")
        hr = ole.CoCreateInstance(c.byref(clsid), None, 1, c.byref(iid), c.byref(dev))
        if hr != 0:
            raise RuntimeError(f"CoCreateInstance failed: {hr}")
        hr = method(dev, 3, c.c_long, c.POINTER(GUID), c.POINTER(c.c_void_p), c.c_ulong)(
            dev, c.byref(category), c.byref(enum), 0)
        if hr == 1:
            print("[]")
            return
        if hr != 0:
            raise RuntimeError(f"CreateClassEnumerator failed: {hr}")
        while True:
            moniker = c.c_void_p()
            fetched = c.c_ulong()
            hr = method(enum, 3, c.c_long, c.c_ulong, c.POINTER(c.c_void_p), c.POINTER(c.c_ulong))(
                enum, 1, c.byref(moniker), c.byref(fetched))
            if hr != 0:
                break
            bag = c.c_void_p()
            try:
                hr = method(moniker, 9, c.c_long, c.c_void_p, c.c_void_p,
                            c.POINTER(GUID), c.POINTER(c.c_void_p))(
                    moniker, None, None, c.byref(bag_iid), c.byref(bag))
                name = "Unknown"
                if hr == 0:
                    variant = c.create_string_buffer(32)
                    hr = method(bag, 3, c.c_long, c.c_wchar_p, c.c_void_p, c.c_void_p)(
                        bag, "FriendlyName", variant, None)
                    if hr == 0 and c.c_ushort.from_buffer(variant).value == 8:
                        name = c.wstring_at(c.c_void_p.from_buffer(variant, 8).value)
                    automation.VariantClear(variant)
                rows.append({"index": len(rows), "name": name})
            finally:
                release(bag)
                release(moniker)
        print(json.dumps(rows, ensure_ascii=False, indent=2))
    finally:
        release(enum)
        release(dev)
        ole.CoUninitialize()


if __name__ == "__main__":
    main()
