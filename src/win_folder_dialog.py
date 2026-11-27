"""Native Windows Explorer folder picker using COM IFileOpenDialog (FOS_PICKFOLDERS).

Opens the modern Windows 10/11 File Explorer folder selection dialog directly in front
of the user's active browser window using AttachThreadInput + a topmost Win32 owner.
"""

from __future__ import annotations

import ctypes
import ctypes.wintypes as wt
import os
import sys
from pathlib import Path

if os.name == "nt":
    ole32 = ctypes.windll.ole32
    shell32 = ctypes.windll.shell32
    user32 = ctypes.windll.user32
    kernel32 = ctypes.windll.kernel32


class GUID(ctypes.Structure):
    _fields_ = [
        ("Data1", wt.DWORD),
        ("Data2", wt.WORD),
        ("Data3", wt.WORD),
        ("Data4", ctypes.c_ubyte * 8),
    ]

    @classmethod
    def from_string(cls, uuid_str: str) -> "GUID":
        import uuid

        u = uuid.UUID(uuid_str)
        d1, d2, d3, d4_hi, d4_lo, node = u.fields
        tail = bytes([d4_hi, d4_lo]) + node.to_bytes(6, "big")
        return cls(d1, d2, d3, (ctypes.c_ubyte * 8)(*tail))


CLSID_FileOpenDialog = "{DC1C5A9C-E88A-4dde-A5A1-60F82A20AEF7}"
IID_IFileOpenDialog = "{d57c7288-d4ad-4768-be02-9d969532d960}"
IID_IShellItem = "{43826d1e-e718-42ee-bc55-a1e261c37bfe}"

CLSCTX_INPROC_SERVER = 0x1
COINIT_APARTMENTTHREADED = 0x2
COINIT_DISABLE_OLE1DDE = 0x4

FOS_PICKFOLDERS = 0x00000020
FOS_FORCEFILESYSTEM = 0x00000040
FOS_PATHMUSTEXIST = 0x00000800
SIGDN_FILESYSPATH = 0x80058000
HRESULT_CANCELLED = 0x800704C7  # ERROR_CANCELLED

WS_POPUP = 0x80000000
WS_EX_TOPMOST = 0x00000008
WS_EX_TOOLWINDOW = 0x00000080
SW_SHOW = 5
HWND_TOPMOST = -1
SWP_NOMOVE = 0x0002
SWP_NOSIZE = 0x0001
SWP_SHOWWINDOW = 0x0040


def _vtable_func(com_ptr: ctypes.c_void_p, index: int, restype, *argtypes):
    vtable = ctypes.cast(com_ptr, ctypes.POINTER(ctypes.POINTER(ctypes.c_void_p))).contents
    fn_type = ctypes.WINFUNCTYPE(restype, ctypes.c_void_p, *argtypes)
    return fn_type(vtable[index])


def _create_foreground_owner() -> wt.HWND:
    """Create a tiny topmost Win32 window and attach to the foreground thread so the dialog pops on top."""
    kernel32.GetModuleHandleW.argtypes = [wt.LPCWSTR]
    kernel32.GetModuleHandleW.restype = wt.HMODULE
    kernel32.GetCurrentThreadId.argtypes = []
    kernel32.GetCurrentThreadId.restype = wt.DWORD

    user32.CreateWindowExW.restype = wt.HWND
    user32.CreateWindowExW.argtypes = [
        wt.DWORD, wt.LPCWSTR, wt.LPCWSTR, wt.DWORD,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        wt.HWND, wt.HMENU, wt.HINSTANCE, wt.LPVOID,
    ]
    user32.GetForegroundWindow.argtypes = []
    user32.GetForegroundWindow.restype = wt.HWND
    user32.GetWindowThreadProcessId.argtypes = [wt.HWND, ctypes.POINTER(wt.DWORD)]
    user32.GetWindowThreadProcessId.restype = wt.DWORD
    user32.AttachThreadInput.argtypes = [wt.DWORD, wt.DWORD, wt.BOOL]
    user32.AttachThreadInput.restype = wt.BOOL
    user32.AllowSetForegroundWindow.argtypes = [wt.DWORD]
    user32.AllowSetForegroundWindow.restype = wt.BOOL
    user32.ShowWindow.argtypes = [wt.HWND, ctypes.c_int]
    user32.ShowWindow.restype = wt.BOOL
    user32.SetWindowPos.argtypes = [
        wt.HWND, wt.HWND, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, wt.UINT
    ]
    user32.SetWindowPos.restype = wt.BOOL
    user32.BringWindowToTop.argtypes = [wt.HWND]
    user32.BringWindowToTop.restype = wt.BOOL
    user32.SetForegroundWindow.argtypes = [wt.HWND]
    user32.SetForegroundWindow.restype = wt.BOOL
    user32.SetFocus.argtypes = [wt.HWND]
    user32.SetFocus.restype = wt.HWND
    user32.DestroyWindow.argtypes = [wt.HWND]
    user32.DestroyWindow.restype = wt.BOOL

    hinst = kernel32.GetModuleHandleW(None)
    hwnd = user32.CreateWindowExW(
        WS_EX_TOPMOST | WS_EX_TOOLWINDOW,
        "STATIC",
        "",
        WS_POPUP,
        -10,
        -10,
        1,
        1,
        None,
        None,
        hinst,
        None,
    )
    if not hwnd:
        return None

    fg_hwnd = user32.GetForegroundWindow()
    cur_tid = kernel32.GetCurrentThreadId()
    fg_tid = user32.GetWindowThreadProcessId(fg_hwnd, None) if fg_hwnd else 0

    attached = False
    if fg_tid and fg_tid != cur_tid:
        attached = bool(user32.AttachThreadInput(fg_tid, cur_tid, True))
    try:
        user32.AllowSetForegroundWindow(wt.DWORD(0xFFFFFFFF))
        user32.ShowWindow(hwnd, SW_SHOW)
        user32.SetWindowPos(hwnd, wt.HWND(HWND_TOPMOST), 0, 0, 0, 0, SWP_NOMOVE | SWP_NOSIZE | SWP_SHOWWINDOW)
        user32.BringWindowToTop(hwnd)
        user32.SetForegroundWindow(hwnd)
        user32.SetFocus(hwnd)
    finally:
        if attached:
            user32.AttachThreadInput(fg_tid, cur_tid, False)
    return hwnd


def show_windows_folder_dialog(
    initial_dir: str | None = None,
    title: str = "Select Folder for FileFetch",
    *,
    dry_run: bool = False,
) -> str | None:
    """Display the native Windows Explorer folder picker and return the selected path or None."""
    if os.name != "nt":
        return None

    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(2)
    except Exception:
        try:
            user32.SetProcessDPIAware()
        except Exception:
            pass

    hr_init = ole32.CoInitializeEx(None, COINIT_APARTMENTTHREADED | COINIT_DISABLE_OLE1DDE)
    com_initialized = hr_init in (0, 1)  # S_OK or S_FALSE

    dialog_ptr = ctypes.c_void_p()
    folder_item_ptr = ctypes.c_void_p()
    result_item_ptr = ctypes.c_void_p()
    owner_hwnd = None

    try:
        clsid = GUID.from_string(CLSID_FileOpenDialog)
        iid_dialog = GUID.from_string(IID_IFileOpenDialog)
        ole32.CoCreateInstance.argtypes = [
            ctypes.POINTER(GUID), ctypes.c_void_p, wt.DWORD,
            ctypes.POINTER(GUID), ctypes.POINTER(ctypes.c_void_p),
        ]
        ole32.CoCreateInstance.restype = ctypes.c_long

        hr = ole32.CoCreateInstance(
            ctypes.byref(clsid),
            None,
            CLSCTX_INPROC_SERVER,
            ctypes.byref(iid_dialog),
            ctypes.byref(dialog_ptr),
        )
        if hr != 0 or not dialog_ptr.value:
            raise OSError(f"CoCreateInstance(FileOpenDialog) failed: 0x{hr & 0xFFFFFFFF:08X}")

        # GetOptions (vtable 10) & SetOptions (vtable 9)
        get_options = _vtable_func(dialog_ptr, 10, ctypes.c_long, ctypes.POINTER(wt.DWORD))
        set_options = _vtable_func(dialog_ptr, 9, ctypes.c_long, wt.DWORD)
        opts = wt.DWORD(0)
        hr = get_options(dialog_ptr, ctypes.byref(opts))
        if hr == 0:
            set_options(dialog_ptr, opts.value | FOS_PICKFOLDERS | FOS_FORCEFILESYSTEM | FOS_PATHMUSTEXIST)

        # SetTitle (vtable 17)
        set_title = _vtable_func(dialog_ptr, 17, ctypes.c_long, wt.LPCWSTR)
        set_title(dialog_ptr, title)

        # Set initial folder via SHCreateItemFromParsingName + SetFolder (vtable 12)
        if initial_dir:
            cleaned = initial_dir.strip().strip('"').strip("'")
            if cleaned and Path(cleaned).is_dir():
                iid_shell_item = GUID.from_string(IID_IShellItem)
                shell32.SHCreateItemFromParsingName.argtypes = [
                    wt.LPCWSTR, ctypes.c_void_p, ctypes.POINTER(GUID), ctypes.POINTER(ctypes.c_void_p)
                ]
                shell32.SHCreateItemFromParsingName.restype = ctypes.c_long
                hr_item = shell32.SHCreateItemFromParsingName(
                    str(Path(cleaned).resolve()),
                    None,
                    ctypes.byref(iid_shell_item),
                    ctypes.byref(folder_item_ptr),
                )
                if hr_item == 0 and folder_item_ptr.value:
                    set_folder = _vtable_func(dialog_ptr, 12, ctypes.c_long, ctypes.c_void_p)
                    set_folder(dialog_ptr, folder_item_ptr)

        if dry_run:
            return "DRY_RUN_OK"

        owner_hwnd = _create_foreground_owner()

        # IModalWindow::Show (vtable 3)
        show_fn = _vtable_func(dialog_ptr, 3, ctypes.c_long, wt.HWND)
        hr_show = show_fn(dialog_ptr, owner_hwnd)
        if (hr_show & 0xFFFFFFFF) == HRESULT_CANCELLED or hr_show != 0:
            return None

        # IFileDialog::GetResult (vtable 20)
        get_result = _vtable_func(dialog_ptr, 20, ctypes.c_long, ctypes.POINTER(ctypes.c_void_p))
        hr_res = get_result(dialog_ptr, ctypes.byref(result_item_ptr))
        if hr_res != 0 or not result_item_ptr.value:
            return None

        # IShellItem::GetDisplayName (vtable 5)
        get_display_name = _vtable_func(
            result_item_ptr, 5, ctypes.c_long, wt.DWORD, ctypes.POINTER(wt.LPWSTR)
        )
        path_ptr = wt.LPWSTR()
        hr_name = get_display_name(result_item_ptr, SIGDN_FILESYSPATH, ctypes.byref(path_ptr))
        if hr_name != 0 or not path_ptr.value:
            return None

        selected_path = str(path_ptr.value)
        ole32.CoTaskMemFree.argtypes = [ctypes.c_void_p]
        ole32.CoTaskMemFree.restype = None
        ole32.CoTaskMemFree(path_ptr)
        return selected_path
    finally:
        if owner_hwnd:
            try:
                user32.DestroyWindow(owner_hwnd)
            except Exception:
                pass
        for ptr in (result_item_ptr, folder_item_ptr, dialog_ptr):
            if ptr.value:
                try:
                    release_fn = _vtable_func(ptr, 2, wt.ULONG)
                    release_fn(ptr)
                except Exception:
                    pass
        if com_initialized:
            ole32.CoUninitialize()


if __name__ == "__main__":
    init_arg = sys.argv[1] if len(sys.argv) > 1 else None
    result = show_windows_folder_dialog(initial_dir=init_arg)
    if result:
        print(result, flush=True)
