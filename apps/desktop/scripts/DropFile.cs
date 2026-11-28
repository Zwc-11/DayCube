// A file dropped on a window the way Explorer drops it: OLE drag and drop, across processes. The source
// calls ole32!DoDragDrop; OLE finds the IDropTarget registered on the window under the cursor and calls its
// DragEnter, DragOver and Drop. A window that lets WebView2 take the drop (.disable_drag_drop_handler() in the
// app's lib.rs) answers with an effect; one whose shell takes it over does not, and the page never sees the file.
//
//     Add-Type -Path DropFile.cs -ReferencedAssemblies System.Windows.Forms
//     [DropFile]::Drop($windowHandle, 'C:\path\walk.mp4', 30000)   # "dropped effect=1 ..." or "cancelled ..." or "error ..."
//
// Plain C# 5 on purpose: Windows PowerShell 5.1 compiles Add-Type sources with the .NET Framework's csc, which
// knows no later syntax; PowerShell 7 compiles the same text.
using System;
using System.Collections.Specialized;
using System.Diagnostics;
using System.IO;
using System.Runtime.InteropServices;
using System.Threading;
using System.Windows.Forms;
using IComDataObject = System.Runtime.InteropServices.ComTypes.IDataObject;

public static class DropFile
{
    // OLE's answers (winerror.h, oleidl.h): the codes of DoDragDrop and of the source's two callbacks.
    private const int S_OK = 0;
    private const int DRAGDROP_S_DROP = 0x00040100;
    private const int DRAGDROP_S_CANCEL = 0x00040101;
    private const int DRAGDROP_S_USEDEFAULTCURSORS = 0x00040102;

    private const int DROPEFFECT_NONE = 0;
    private const int DROPEFFECT_COPY = 1;
    private const int DROPEFFECT_MOVE = 2;
    private const int DROPEFFECT_LINK = 4;
    private const int DROPEFFECT_ANY = DROPEFFECT_COPY | DROPEFFECT_MOVE | DROPEFFECT_LINK;

    private const uint INPUT_MOUSE = 0;
    private const uint MOUSEEVENTF_MOVE = 0x0001;
    private const uint MOUSEEVENTF_VIRTUALDESK = 0x4000;
    private const uint MOUSEEVENTF_ABSOLUTE = 0x8000;
    private const int ABSOLUTE_RANGE = 65536;       // SendInput's absolute coordinates run 0..65535 across the desktop

    private const int SM_XVIRTUALSCREEN = 76;
    private const int SM_YVIRTUALSCREEN = 77;
    private const int SM_CXVIRTUALSCREEN = 78;
    private const int SM_CYVIRTUALSCREEN = 79;

    private const int SW_RESTORE = 9;
    private const uint GA_ROOT = 2;

    private const int MOVE_EVERY_MS = 30;           // OLE's drag loop advances on input, so input is sent while it lasts
    private const int ACCEPTED_IN_A_ROW = 3;        // GiveFeedback calls with an effect before the source lets go
    private const int JOIN_SLACK_MS = 15000;        // after the source's own time is up, for the drag to unwind
    private const int ASIDE_PIXELS = 1;             // how far the mouse moves off the target point and back
    private const int STOP_WAIT_MS = 300;           // for the mouse thread to see that the drag is over
    private const uint INPUTS_PER_CALL = 1;
    private const int SETTLE_MS = 300;              // after the window is raised and the cursor placed, before the drag starts

    [StructLayout(LayoutKind.Sequential)]
    private struct POINT { public int X; public int Y; }

    [StructLayout(LayoutKind.Sequential)]
    private struct RECT { public int Left; public int Top; public int Right; public int Bottom; }

    // INPUT holds a union of which the mouse record is the largest: 40 bytes on x64 (the record starts
    // at 8, for its pointer), 28 on x86. A nested struct gives that layout.
    [StructLayout(LayoutKind.Sequential)]
    private struct MOUSEINPUT
    {
        public int dx;
        public int dy;
        public uint mouseData;
        public uint dwFlags;
        public uint time;
        public IntPtr dwExtraInfo;
    }

    [StructLayout(LayoutKind.Sequential)]
    private struct INPUT { public uint type; public MOUSEINPUT mi; }

    [DllImport("user32.dll")] private static extern bool IsWindow(IntPtr window);
    [DllImport("user32.dll")] private static extern bool IsIconic(IntPtr window);
    [DllImport("user32.dll")] private static extern bool ShowWindow(IntPtr window, int command);
    [DllImport("user32.dll")] private static extern bool BringWindowToTop(IntPtr window);
    [DllImport("user32.dll")] private static extern bool SetForegroundWindow(IntPtr window);
    [DllImport("user32.dll")] private static extern IntPtr GetForegroundWindow();
    [DllImport("user32.dll")] private static extern uint GetWindowThreadProcessId(IntPtr window, out uint processId);
    [DllImport("user32.dll")] private static extern bool AttachThreadInput(uint thread, uint threadToAttachTo, bool attach);
    [DllImport("user32.dll")] private static extern bool GetClientRect(IntPtr window, out RECT rect);
    [DllImport("user32.dll")] private static extern bool ClientToScreen(IntPtr window, ref POINT point);
    [DllImport("user32.dll")] private static extern bool SetCursorPos(int x, int y);
    [DllImport("user32.dll")] private static extern bool GetCursorPos(out POINT point);
    [DllImport("user32.dll")] private static extern IntPtr WindowFromPoint(POINT point);
    [DllImport("user32.dll")] private static extern IntPtr GetAncestor(IntPtr window, uint flags);
    [DllImport("user32.dll")] private static extern int GetSystemMetrics(int index);
    [DllImport("user32.dll", SetLastError = true)] private static extern uint SendInput(uint count, INPUT[] inputs, int size);
    [DllImport("kernel32.dll")] private static extern uint GetCurrentThreadId();
    [DllImport("ole32.dll")] private static extern int OleInitialize(IntPtr reserved);
    [DllImport("ole32.dll")] private static extern void OleUninitialize();
    [DllImport("ole32.dll")]
    private static extern int DoDragDrop(
        [MarshalAs(UnmanagedType.Interface)] IComDataObject dataObject,
        [MarshalAs(UnmanagedType.Interface)] IDropSource dropSource,
        int allowedEffects,
        out int effect);

    [ComImport, Guid("00000121-0000-0000-C000-000000000046"), InterfaceType(ComInterfaceType.InterfaceIsIUnknown)]
    public interface IDropSource
    {
        [PreserveSig] int QueryContinueDrag([MarshalAs(UnmanagedType.Bool)] bool escapePressed, int keyState);
        [PreserveSig] int GiveFeedback(int effect);
    }

    // What happened, kept in static fields so that every result, a timeout's too, can say it (one drag at a time).
    private static volatile int queryCalls;
    private static volatile int feedbackCalls;
    private static volatile int inputCalls;
    private static volatile int inputsRefused;        // SendInput calls that inserted no event
    private static int firstInputReturn = -1;
    private static int firstInputError = -1;
    private static string cursorNote = "cursor not placed";
    private static string foregroundNote = "foreground not checked";

    private static string Evidence()
    {
        return "[SendInput first returned " + firstInputReturn + " (Win32 error " + firstInputError + "), " + inputCalls
            + " calls, " + inputsRefused + " inserted nothing; " + cursorNote + "; " + foregroundNote
            + "; QueryContinueDrag " + queryCalls + " calls, GiveFeedback " + feedbackCalls + " calls]";
    }

    // The source: it holds the drag until the target has answered with an effect for a few DragOver calls
    // (WebView2 answers only after its page has run its dragover handler, a few calls after DragEnter), then
    // drops; when the time is up, or Escape is pressed, it cancels.
    [ComVisible(true), ClassInterface(ClassInterfaceType.None)]
    public sealed class Source : IDropSource
    {
        private readonly Stopwatch clock = Stopwatch.StartNew();
        private readonly int limitMs;
        private int accepted;
        public int Feedback;
        public int LastEffect;
        public string Why = "";

        public Source(int limitMs) { this.limitMs = limitMs; }

        public int QueryContinueDrag(bool escapePressed, int keyState)
        {
            queryCalls++;
            if (escapePressed) { Why = "Escape pressed"; return DRAGDROP_S_CANCEL; }
            if (accepted >= ACCEPTED_IN_A_ROW) return DRAGDROP_S_DROP;
            if (clock.ElapsedMilliseconds > limitMs)
            {
                Why = "no drop target accepted the drag within " + limitMs + " ms";
                return DRAGDROP_S_CANCEL;
            }
            return S_OK;
        }

        public int GiveFeedback(int effect)
        {
            Feedback++;
            feedbackCalls++;
            LastEffect = effect;
            accepted = (effect & DROPEFFECT_ANY) != DROPEFFECT_NONE ? accepted + 1 : 0;
            return DRAGDROP_S_USEDEFAULTCURSORS;
        }
    }

    // A one-pixel move of the mouse, back and forth, every MOVE_EVERY_MS while the drag lasts: each is a
    // WM_MOUSEMOVE for OLE's loop, which then asks the target (DragOver) and the source (GiveFeedback,
    // QueryContinueDrag). Absolute positions, not relative ones: a relative move of one count can come out as
    // no move at all under pointer acceleration.
    private sealed class Jiggle
    {
        private readonly POINT home;
        private readonly int lastsMs;
        private volatile bool stopped;
        private Thread thread;

        public Jiggle(POINT home, int lastsMs) { this.home = home; this.lastsMs = lastsMs; }

        public void Start()
        {
            thread = new Thread(Run);
            thread.IsBackground = true;
            thread.Start();
        }

        public void Stop()
        {
            stopped = true;
            thread.Join(STOP_WAIT_MS);
        }

        private void Run()
        {
            Stopwatch clock = Stopwatch.StartNew();
            bool aside = false;
            while (!stopped && clock.ElapsedMilliseconds < lastsMs)
            {
                MoveTo(aside ? home.X + ASIDE_PIXELS : home.X, home.Y);
                aside = !aside;
                Thread.Sleep(MOVE_EVERY_MS);
            }
        }
    }

    // The least absolute coordinate that the system maps back to this pixel of an extent of pixels.
    private static int Normalize(int pixel, int extent)
    {
        if (extent <= 0) extent = 1;
        return (int)(((long)pixel * ABSOLUTE_RANGE + extent - 1) / extent);
    }

    private static void MoveTo(int x, int y)
    {
        INPUT[] input = new INPUT[1];
        input[0].type = INPUT_MOUSE;
        input[0].mi.dx = Normalize(x - GetSystemMetrics(SM_XVIRTUALSCREEN), GetSystemMetrics(SM_CXVIRTUALSCREEN));
        input[0].mi.dy = Normalize(y - GetSystemMetrics(SM_YVIRTUALSCREEN), GetSystemMetrics(SM_CYVIRTUALSCREEN));
        input[0].mi.dwFlags = MOUSEEVENTF_MOVE | MOUSEEVENTF_ABSOLUTE | MOUSEEVENTF_VIRTUALDESK;
        uint sent = SendInput(INPUTS_PER_CALL, input, Marshal.SizeOf(typeof(INPUT)));
        int error = sent == 0 ? Marshal.GetLastWin32Error() : 0;
        if (inputCalls == 0) { firstInputReturn = (int)sent; firstInputError = error; }
        inputCalls++;
        if (sent == 0) inputsRefused++;
    }

    // The window to the front. Windows refuses SetForegroundWindow to a process that did not get the last
    // input; sharing the input state of the foreground window's thread for the call gets round that.
    private static bool Raise(IntPtr window)
    {
        if (IsIconic(window)) ShowWindow(window, SW_RESTORE);
        if (SetForegroundWindow(window)) return true;
        uint processId;
        uint foreground = GetWindowThreadProcessId(GetForegroundWindow(), out processId);
        uint own = GetCurrentThreadId();
        bool attached = foreground != 0 && foreground != own && AttachThreadInput(own, foreground, true);
        BringWindowToTop(window);
        bool raised = SetForegroundWindow(window);
        if (attached) AttachThreadInput(own, foreground, false);
        return raised;
    }

    // The cursor to the middle of the window's client area; false when it cannot be put there.
    private static bool Aim(IntPtr window, out POINT screen)
    {
        screen = new POINT();
        RECT client;
        if (!GetClientRect(window, out client)) return false;
        screen.X = (client.Left + client.Right) / 2;
        screen.Y = (client.Top + client.Bottom) / 2;
        if (!ClientToScreen(window, ref screen)) return false;
        bool placed = SetCursorPos(screen.X, screen.Y);
        POINT now;
        bool read = GetCursorPos(out now);
        cursorNote = "SetCursorPos(" + screen.X + "," + screen.Y + ") " + placed + ", GetCursorPos "
            + (read ? now.X + "," + now.Y : "failed");
        return placed;
    }

    private static string Drag(IntPtr window, string path, int timeoutMs)
    {
        if (!IsWindow(window)) return "error 0x" + window.ToInt64().ToString("X") + " is not a window";
        if (!File.Exists(path)) return "error no file " + path;
        bool front = Raise(window);
        POINT at;
        if (!Aim(window, out at)) return "error could not put the cursor in the window's client area";
        Thread.Sleep(SETTLE_MS);
        IntPtr top = GetForegroundWindow();
        foregroundNote = "foreground window is " + (top != IntPtr.Zero && GetAncestor(top, GA_ROOT) == GetAncestor(window, GA_ROOT) ? "the target's" : "not the target's");
        IntPtr under = WindowFromPoint(at);
        string over = under != IntPtr.Zero && GetAncestor(under, GA_ROOT) == GetAncestor(window, GA_ROOT) ? "window" : "covered";

        StringCollection files = new StringCollection();
        files.Add(path);
        DataObject data = new DataObject();
        data.SetFileDropList(files);
        IComDataObject com = data as IComDataObject;
        if (com == null) return "error this runtime's DataObject is not a COM data object";

        Source source = new Source(timeoutMs);
        Jiggle jiggle = new Jiggle(at, timeoutMs + JOIN_SLACK_MS);
        int effect;
        int result;
        jiggle.Start();
        try { result = DoDragDrop(com, source, DROPEFFECT_COPY, out effect); }
        finally { jiggle.Stop(); }
        GC.KeepAlive(data);
        GC.KeepAlive(source);

        string seen = "(foreground=" + front + ", cursor over the " + over + ", " + source.Feedback + " feedback calls, last effect " + source.LastEffect + ")";
        if (result == DRAGDROP_S_DROP) return "dropped effect=" + effect + " " + seen + " " + Evidence();
        if (result == DRAGDROP_S_CANCEL) return "cancelled: " + source.Why + " " + seen + " " + Evidence();
        return "error DoDragDrop returned 0x" + result.ToString("X8") + " " + seen + " " + Evidence();
    }

    private static string Run(IntPtr window, string path, int timeoutMs)
    {
        int started = OleInitialize(IntPtr.Zero);
        if (started < 0) return "error OleInitialize returned 0x" + started.ToString("X8");
        try { return Drag(window, path, timeoutMs); }
        catch (Exception e) { return "error " + e.GetType().Name + ": " + e.Message + " " + Evidence(); }
        finally { OleUninitialize(); }
    }

    // Drops the file at `path` on the middle of `window`'s client area, on a thread of its own (OLE wants an
    // STA that pumps messages while the drag lasts). Waits at most `timeoutMs` for the target to accept.
    public static string Drop(IntPtr window, string path, int timeoutMs)
    {
        queryCalls = 0; feedbackCalls = 0; inputCalls = 0; inputsRefused = 0;
        firstInputReturn = -1; firstInputError = -1;
        cursorNote = "cursor not placed"; foregroundNote = "foreground not checked";
        string result = "error the drag did not run";
        Thread thread = new Thread(delegate () { result = Run(window, path, timeoutMs); });
        thread.SetApartmentState(ApartmentState.STA);
        thread.IsBackground = true;
        thread.Start();
        if (!thread.Join(timeoutMs + JOIN_SLACK_MS)) return "error the drag did not return within " + (timeoutMs + JOIN_SLACK_MS) + " ms " + Evidence();
        return result.Replace("\r", " ").Replace("\n", " ");
    }
}
