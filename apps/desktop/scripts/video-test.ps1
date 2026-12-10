# RUNS IN WINDOWS POWERSHELL 5.1 (the workflow step is `shell: powershell`), not pwsh 7: DropFile.cs and the probe
# below are plain C# 5 that the .NET Framework's csc compiles against System.dll and System.Windows.Forms.dll. pwsh 7
# compiles with Roslyn against .NET 9's split reference set (System.Collections.Specialized, WinForms'
# Primitives assemblies are separate there), which `-ReferencedAssemblies System.Windows.Forms` does not cover.
# The script uses nothing newer than 5.1: no ternary, no ??, no &&, no -Parallel, no ConvertFrom-Json -AsHashtable.
#
# The installed app turns a video dropped on its window into a world (CI, windows-latest, after smoke-test.ps1
# has installed the app). The app starts without the "3D from video" GPU pack, as it is at a user's first video:
#  1. start the app (--self-test: the API, the window and the injected token are checked first) on a new vault, and take
#     from its report which GPU the window draws with and how long its frames take (reported, never a failure);
#  2. find out whether a real drop is possible on this runner: drop the video with OLE on a plain WinForms window;
#  3. look at the pack (GET /api/packs/poses). Not installed, the usual case: the dropped video must WAIT for it, and
#     the install is asked for as the viewer's Install button asks (POST /api/packs/poses/install), after the job is seen
#     to wait. Installed already (a PC that has been used): the script notes "pack already installed" and goes straight
#     to the drop, once the depth models the API keeps loaded are ready;
#  4. drop the video on the app's window as Explorer does (the API's record of the window's requests must show its
#     POST /api/videos, with the token) or, where this runner cannot drop, POST it as the window's page would;
#  5. the job: asserted to wait (GET /api/jobs/<id> says queued, waiting for poses, and the pack says not installed),
#     then the install is asked for, and the job is followed through the install (the app's own code: the bundled uv,
#     the locked environment, the depth models) and its scan to the end;
#  6. the world: the scan's moment in the vault with its mesh and frames, the inbox empty, the world listed (GET /api/worlds
#     is asked again every second for up to a minute; a world it never lists fails, with worlds-evidence.json saying why);
#  7. the screen, with the window on the world;
#  8. close the app: nothing from the install or from the packs is left running.
# Writes everything to $Out (video-test.json has every number). Exits non-zero on any failure.
param(
  [Parameter(Mandatory = $true)][string]$Video,
  [Parameter(Mandatory = $true)][string]$Out,
  [string]$Exe = '',   # DayCube.exe, where the app is not found by itself
  [switch]$NoDrag      # never touch the mouse: no control window, no OLE drop; the video is POSTed as the page would
)
$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'   # 5.1 draws Invoke-WebRequest's progress bar, which slows it down
New-Item -ItemType Directory -Force -Path $Out | Out-Null
$Out = (Resolve-Path -LiteralPath $Out).Path
$Video = (Resolve-Path -LiteralPath $Video).Path
$exeGiven = $Exe   # names are case-insensitive: a script variable $exe would share the parameter's [string] type; the app's file is $appExe

$day = '2026-10-21'   # the video's container creation time (fixtures/video-walk/README.md), in America/Toronto
# The limits. The install is the old --install-pack step's (45 minutes: the environment of several GB and the models, on a
# slow runner), the scan the old scan's (20 minutes). The app is held open (--hold) for both and five minutes more: the
# self-test app ends itself that many seconds after its report.
$installLimitMinutes = 45
$scanLimitMinutes = 20
# The trained splat (step 6b) waits for the training job after the track, up to SPLAT_WAIT_S. An ESTIMATE, not a measurement of a
# video scan (none has been trained on the PC yet): Brush 0.3.0 on the RTX 5070 took 36 to 38 minutes for 30000 steps at 1440 px
# and up to 4 M splats (docs/splat.md), 13.4 steps a second; a video scan trains VIDEO_STEPS = 15000 steps at 960 px and up to
# 2 M splats (splat/run.py), so at that slowest rate 15000 / 13.4 = 1119 s. Its first 1800 steps took 88 s (20.5 steps a second, at
# 2.15 M splats), which would give 730 s. Add about 100 s for the frames, the track before it (10 to 20 s) and Brush's start, and
# 25 % for a slower card: 1500 s. The app is held open that long more (--hold).
$splatWaitS = 1500
$splatPollS = 5
# The painting (step 6a) runs after the track and before the training, where the "Imagined views" pack is installed; it is
# followed up to IMAGINE_WAIT_S. An ESTIMATE: the one painting measured, with the legacy settings (UniPC, 30 steps with
# guidance) on the RTX 5070, spent 1145 s in the painter (92.4 s reading the prompt, 72.4 s loading, 914.5 s painting, 66.2 s
# decoding; docs/imagined-server.md). The rCM default paints 4 network passes in place of 60 and is not measured yet. Add the
# request on the processor, the hand-over of the card to the painter and back (the depth models' load, about 30 s) and the
# lift through the depth models: 1800 s holds even a legacy painting. The app is held open that long more (--hold).
$imagineWaitS = 1800
$holdSeconds = ($installLimitMinutes + $scanLimitMinutes + 5) * 60 + $imagineWaitS + $splatWaitS
# The worlds check (step 6) asks GET /api/worlds again every WORLDS_POLL_S seconds, for up to WORLDS_WAIT_S seconds, before it
# fails: the API lists a scan only where it can read the moment's scene.json and meta.json, and the track job that starts right
# after a scan on a GPU rewrites scene.json. 60 s is an estimate of that job's length with a margin, not a measurement: the walk is
# 20 s long and a track is made at LIVE_FPS 10 (videoscan/track.py), so 200 frames in about 60 windows; a depth call took 0.043 s
# on an RTX 5070 (request 74), so about 9 s of depth, 1 to 5 s of the people model (docs/live.md, the same card, estimated) and the
# writes of 600 small files: about 10 to 20 s in all, and the wait is three times the upper figure.
$worldsPollS = 1
$worldsWaitS = 60
$result = [ordered]@{ video = $Video; bytes = (Get-Item -LiteralPath $Video).Length }
$app = $null          # DayCube's process, once started
$vault = $null
$port = 0
$headers = @{}

# UTF-8 without a byte order mark (5.1's Set-Content -Encoding UTF8 writes one).
function Write-Text([string]$Path, [string]$Text) {
  [IO.File]::WriteAllText($Path, $Text, (New-Object Text.UTF8Encoding($false)))
}

function Save-Result {
  Write-Text (Join-Path $Out 'video-test.json') ($result | ConvertTo-Json -Depth 8)
}

# taskkill without /F asks the process's windows to close (WM_CLOSE); with /F it ends the tree.
function Stop-Tree([int]$ProcessId, [bool]$Force) {
  $arguments = @('/PID', "$ProcessId", '/T')
  $name = 'taskkill-close'
  if ($Force) { $arguments += '/F'; $name = 'taskkill-force' }
  Start-Process -FilePath 'taskkill.exe' -ArgumentList $arguments -Wait -WindowStyle Hidden `
    -RedirectStandardOutput (Join-Path $Out "$name.txt") -RedirectStandardError (Join-Path $Out "$name.err")
}

function Show-Tail([string]$Path, [int]$Lines) {
  if (Test-Path -LiteralPath $Path) {
    Write-Host "--- last $Lines lines of $Path"
    Get-Content -LiteralPath $Path -Tail $Lines | ForEach-Object { Write-Host $_ }
  }
}

function Save-Evidence {
  if ($vault) {
    New-Item -ItemType Directory -Force -Path (Join-Path $Out 'vault-logs') | Out-Null
    Copy-Item -Recurse -Force (Join-Path $vault 'logs\*') (Join-Path $Out 'vault-logs') -ErrorAction SilentlyContinue
  }
  Copy-Item -Force (Join-Path $env:LOCALAPPDATA 'app.daycube.desktop\packs\poses.log') $Out -ErrorAction SilentlyContinue
  Copy-Item -Force (Join-Path $env:LOCALAPPDATA 'app.daycube.desktop\packs\poses.state') $Out -ErrorAction SilentlyContinue
}

function Fail([string]$why) {
  $result['failed'] = $why
  Save-Result
  Write-Host ('::error::' + ($why -replace '\s+', ' '))
  if ($script:app -and -not $script:app.HasExited) { Stop-Tree $script:app.Id $true; Start-Sleep -Seconds 2 }
  Save-Evidence
  if ($vault) {
    Show-Tail (Join-Path $vault 'logs\desktop.log') 30
    Show-Tail (Join-Path $vault 'logs\desktop-api.log') 30
  }
  exit 1
}

# The app's API, as the window calls it.
function Get-Json([string]$Path) {
  $reply = Invoke-WebRequest -UseBasicParsing -TimeoutSec 10 -Uri "http://127.0.0.1:$port$Path" -Headers $headers
  $reply.Content | ConvertFrom-Json
}

# The same, null where the API did not answer.
function Get-JsonOrNull([string]$Path) {
  try { Get-Json $Path } catch { $null }
}

function Get-FolderMb([string]$Path) {
  if (-not (Test-Path -LiteralPath $Path)) { return 0 }
  $total = (Get-ChildItem -LiteralPath $Path -Recurse -File -Force -ErrorAction SilentlyContinue | Measure-Object -Property Length -Sum).Sum
  [math]::Round([double]$total / 1MB, 1)
}

function Get-Seconds($Clock) { [math]::Round($Clock.Elapsed.TotalSeconds, 1) }

# What kind of GPU a WebGL renderer string names: the viewer's classifyGpu (apps/viewer/src/lib/splatBudget.ts), with its three
# patterns tried in its order (software, discrete, integrated). Copied, not imported: this script runs without the repository's
# node. -match ignores case, as the /i there does. Keep the patterns equal to that file's SOFTWARE, DISCRETE and INTEGRATED.
function Get-GpuClass([string]$Name) {
  if (-not $Name) { return 'unknown' }
  if ($Name -match 'swiftshader|llvmpipe|softpipe|lavapipe|basic render|software') { return 'software' }
  if ($Name -match 'nvidia|geforce|quadro|\brtx\b|\bgtx\b|radeon\s*(\(tm\)\s*)?(rx|pro)\b|\barc\b(\(tm\))?\s*a\d|apple m\d+ (pro|max|ultra)') { return 'discrete' }
  if ($Name -match 'intel|\buhd\b|iris|radeon\s*(\(tm\)\s*)?graphics|radeon\s*\d{3}m|\bvega\b|adreno|mali|powervr|apple') { return 'integrated' }
  return 'unknown'
}

# Milliseconds to one decimal, with a point whatever the PC's language is; 'n/a' where there is no number.
function Format-Ms($Value) {
  if ($null -eq $Value) { return 'n/a' }
  ([double]$Value).ToString('0.0', [Globalization.CultureInfo]::InvariantCulture)
}

# A moment under the video's day whose scene has a mesh with triangles and its frames; null before that.
function Find-World {
  foreach ($file in @(Get-ChildItem -Path (Join-Path $vault "$day\moments\*\scene.json") -ErrorAction SilentlyContinue)) {
    try { $scene = Get-Content -LiteralPath $file.FullName -Raw | ConvertFrom-Json } catch { continue }
    $mesh = $scene.mesh
    if ($mesh -and $mesh.triangles -gt 0 -and $mesh.frames -and $mesh.frames.count -gt 0) {
      return [pscustomobject]@{ Moment = $file.Directory.Name; Folder = $file.DirectoryName; Scene = $scene }
    }
  }
  return $null
}

# One ask of GET /api/worlds (step 6): the text of the answer as the API sent it, the error where the ask failed, and the worlds
# the text lists. The text is what is kept as evidence: what ConvertFrom-Json makes of an empty list is not the same in 5.1 and 7.
function Get-WorldsAnswer {
  $text = $null
  $failure = $null
  $list = @()
  try {
    $reply = Invoke-WebRequest -UseBasicParsing -TimeoutSec 10 -Uri "http://127.0.0.1:$port/api/worlds" -Headers $headers
    $text = [string]$reply.Content
    $parsed = $text | ConvertFrom-Json
    if ($parsed -and $parsed.worlds) { $list = @($parsed.worlds) } else { $list = @($parsed) }
    $list = @($list | Where-Object { $null -ne $_ })
  } catch {
    $failure = "$($_.Exception.GetType().Name): $($_.Exception.Message)"
  }
  [pscustomobject]@{ Text = $text; Error = $failure; List = $list }
}

# What the worlds check keeps where GET /api/worlds never lists the scan. world/store.py leaves a scan out without a word where
# reading its scene.json or meta.json raises (a Windows sharing violation is an OSError there) or where its scene shows no world,
# so the evidence tells those apart: every distinct answer, the moment's files, the two files as this script reads them, the
# jobs, the API's log. Each part is read on its own: one that cannot be read says so and the rest are kept.
function Read-Evidence([scriptblock]$Read) {
  try { & $Read } catch { "could not be read: $($_.Exception.GetType().Name): $($_.Exception.Message)" }
}

# At most this many files of a folder are listed, the newest first (the track's folder holds hundreds); count and bytes are all of them.
$maxFilesListed = 200

# One file as evidence: its name under $Base, its size and its last write time (a string: 5.1's ConvertTo-Json writes a date as /Date(n)/).
function Get-FileFact($File, [string]$Base) {
  $name = $File.FullName
  if ($name.StartsWith($Base, [StringComparison]::OrdinalIgnoreCase)) { $name = $name.Substring($Base.Length).TrimStart('\') }
  [ordered]@{
    name    = $name
    bytes   = [long]$File.Length
    written = $File.LastWriteTime.ToString('yyyy-MM-dd HH:mm:ss.fff', [Globalization.CultureInfo]::InvariantCulture)
  }
}

# scene.json and meta.json of the moment, and the files of capture\, mesh\ and track\ (each 'missing' where it is not there).
function Get-MomentFiles([string]$Folder) {
  $files = [ordered]@{}
  foreach ($name in @('scene.json', 'meta.json')) {
    $path = Join-Path $Folder $name
    if (Test-Path -LiteralPath $path -PathType Leaf) { $files[$name] = Get-FileFact (Get-Item -LiteralPath $path -Force) $Folder }
    else { $files[$name] = 'missing' }
  }
  foreach ($name in @('capture', 'mesh', 'track')) {
    $path = Join-Path $Folder $name
    if (-not (Test-Path -LiteralPath $path -PathType Container)) { $files[$name] = 'missing'; continue }
    $all = @(Get-ChildItem -LiteralPath $path -Recurse -File -Force -ErrorAction SilentlyContinue | Sort-Object -Property LastWriteTime -Descending)
    $total = ($all | Measure-Object -Property Length -Sum).Sum
    $files[$name] = [ordered]@{
      count = $all.Count
      bytes = [long]$total
      shown = [math]::Min($all.Count, $maxFilesListed)
      files = @($all | Select-Object -First $maxFilesListed | ForEach-Object { Get-FileFact $_ $Folder })
    }
  }
  $files
}

# A JSON file as this script reads it, as Find-World does (Get-Content -Raw, ConvertFrom-Json): its top-level keys, or the
# exception's type and message (and its inner exception's) where it cannot be read or parsed.
function Read-JsonKeys([string]$Path) {
  try {
    $parsed = Get-Content -LiteralPath $Path -Raw -ErrorAction Stop | ConvertFrom-Json
    if ($null -eq $parsed) { return [ordered]@{ read = 'ok'; type = 'null'; top_level_keys = @() } }
    $names = @($parsed.PSObject.Properties | ForEach-Object { [string]$_.Name })
    [ordered]@{ read = 'ok'; type = $parsed.GetType().Name; top_level_keys = $names }
  } catch {
    $failure = [ordered]@{ read = 'failed'; exception = $_.Exception.GetType().FullName; message = $_.Exception.Message }
    if ($_.Exception.InnerException) {
      $failure['inner'] = "$($_.Exception.InnerException.GetType().FullName): $($_.Exception.InnerException.Message)"
    }
    $failure
  }
}

# One job as the API says it: GET $Path, with the job's kind, status, stage, pct and message.
function Get-JobFact([string]$Path) {
  $ask = "GET $Path"
  try {
    $job = Get-Json $Path
    if ($null -eq $job) { return [ordered]@{ ask = $ask; job = 'none: the API answered null' } }
    [ordered]@{ ask = $ask; id = $job.id; kind = $job.kind; status = $job.status; stage = $job.stage; pct = $job.pct; message = $job.message }
  } catch {
    [ordered]@{ ask = $ask; error = "$($_.Exception.GetType().Name): $($_.Exception.Message)" }
  }
}

# The API has no list of its jobs (GET /api/jobs wants a kind and a moment: services/ingest/ingest/api/jobs.py): the scan's own
# job by its id, and the newest track and painting jobs of its moment.
function Get-JobFacts([string]$JobId, [string]$MomentId) {
  $escaped = [uri]::EscapeDataString($MomentId)
  [ordered]@{
    scan    = Get-JobFact "/api/jobs/$JobId"
    track   = Get-JobFact "/api/jobs?kind=track&moment=$escaped"
    splat   = Get-JobFact "/api/jobs?kind=splat&moment=$escaped"
    imagine = Get-JobFact "/api/jobs?kind=imagine&moment=$escaped"
  }
}

# The last $Last lines of the API's log that are not the depth model's own lines ("[INFO ] ..."). Get-Content's strings carry
# note properties in 5.1 that ConvertTo-Json follows without end: each line is made a plain string.
function Get-ApiLogLines([string]$Path, [int]$Last) {
  if (-not (Test-Path -LiteralPath $Path)) { return [ordered]@{ path = $Path; exists = $false; lines = @() } }
  $kept = @(Get-Content -LiteralPath $Path -Encoding UTF8 | Where-Object { $_ -notmatch '\[INFO\s*\]' } |
      Select-Object -Last $Last | ForEach-Object { [string]$_ })
  [ordered]@{ path = $Path; exists = $true; lines = $kept }
}

function Limit-Text($Text, [int]$Max) {
  $one = ([string]$Text) -replace '\s+', ' '
  if ($one.Length -gt $Max) { $one.Substring(0, $Max) + '...' } else { $one }
}

# Print and save what says why the worlds list lacks the scan, before Fail ends the run. $Asks are the asks of step 6, in order.
# Nothing here may end the run itself: Fail follows, with the reason.
function Save-WorldsEvidence($World, $Asks, [string]$JobId, $WaitedS) {
  try {
    $folder = $World.Folder
    $logPath = Join-Path $vault 'logs\desktop-api.log'
    # The first answer, and every one that differs from the ask before it; the last one is kept on its own.
    $answers = @()
    $previous = $null
    foreach ($ask in $Asks) {
      $key = "$($ask.error)|$($ask.text)"
      if ($key -ne $previous) { $answers += $ask }
      $previous = $key
    }
    $lastAsk = $Asks[$Asks.Count - 1]
    $evidence = [ordered]@{
      moment           = $World.Moment
      day              = $day
      asks             = $Asks.Count
      waited_s         = $WaitedS
      first_ask_listed = [bool]$Asks[0].listed
      answers          = $answers
      last_answer      = $lastAsk
      moment_folder    = $folder
      files            = Read-Evidence { Get-MomentFiles $folder }
      scene_json       = Read-Evidence { Read-JsonKeys (Join-Path $folder 'scene.json') }
      meta_json        = Read-Evidence { Read-JsonKeys (Join-Path $folder 'meta.json') }
      jobs             = Read-Evidence { Get-JobFacts $JobId $World.Moment }
      api_log          = Read-Evidence { Get-ApiLogLines $logPath 60 }
    }
    $saved = Join-Path $Out 'worlds-evidence.json'
    Write-Text $saved ($evidence | ConvertTo-Json -Depth 8)

    Write-Host "--- worlds evidence: $($Asks.Count) asks over $WaitedS s, the first listed the scan: $($evidence['first_ask_listed']); saved to $saved"
    foreach ($a in $answers) {
      $said = if ($a.error) { "FAILED $($a.error)" } else { Limit-Text $a.text 400 }
      Write-Host "ask $($a.ask) at $($a.s) s, $($a.worlds) world(s): $said"
    }
    if ($answers[$answers.Count - 1].ask -ne $lastAsk.ask) {
      $said = if ($lastAsk.error) { "FAILED $($lastAsk.error)" } else { Limit-Text $lastAsk.text 400 }
      Write-Host "last ask $($lastAsk.ask) at $($lastAsk.s) s, $($lastAsk.worlds) world(s): $said"
    }
    foreach ($name in @('scene_json', 'meta_json')) {
      $read = $evidence[$name]
      if ($read -is [string]) { $line = $read }
      elseif ($read['read'] -eq 'ok') { $line = "read ok ($($read['type'])), top-level keys: $(@($read['top_level_keys']) -join ', ')" }
      else { $line = "READ FAILED, $($read['exception']): $($read['message'])" }
      Write-Host "$($name -replace '_', '.'): $line"
    }
    $files = $evidence['files']
    if ($files -is [string]) {
      Write-Host "moment files: $files"
    } else {
      foreach ($name in @('scene.json', 'meta.json')) {
        $entry = $files[$name]
        if ($entry -is [string]) { Write-Host "  ${name}: $entry" }
        else { Write-Host "  ${name}: $($entry['bytes']) bytes, written $($entry['written'])" }
      }
      foreach ($name in @('capture', 'mesh', 'track')) {
        $entry = $files[$name]
        if ($entry -is [string]) { Write-Host "  ${name}\: $entry"; continue }
        $newest = ''
        if ($entry['shown'] -gt 0) { $newest = "; newest $($entry['files'][0]['name']), written $($entry['files'][0]['written'])" }
        Write-Host "  ${name}\: $($entry['count']) files, $($entry['bytes']) bytes$newest"
      }
    }
    $jobs = $evidence['jobs']
    if ($jobs -is [string]) {
      Write-Host "jobs: $jobs"
    } else {
      foreach ($label in @('scan', 'track', 'splat', 'imagine')) {
        $one = $jobs[$label]
        if ($one['error']) { Write-Host "  ${label} job, $($one['ask']) failed: $($one['error'])" }
        elseif ($one['job']) { Write-Host "  ${label} job, $($one['ask']): $($one['job'])" }
        else { Write-Host "  ${label} job $($one['id']): kind $($one['kind']), status $($one['status']), stage $($one['stage']), pct $($one['pct']), message '$($one['message'])'" }
      }
    }
    $log = $evidence['api_log']
    if ($log -is [string]) {
      Write-Host "api log: $log"
    } elseif (-not $log['exists']) {
      Write-Host "api log: $($log['path']) does not exist"
    } else {
      Write-Host "--- the last 60 lines of $($log['path']) that are not the depth model's [INFO ] lines ($(@($log['lines']).Count) found)"
      foreach ($line in @($log['lines'])) { Write-Host $line }
    }
  } catch {
    Write-Host "the worlds evidence could not be kept: $($_.Exception.GetType().Name): $($_.Exception.Message)"
  }
}

# Processes whose program is in the install folder or in the packs folder (the poses worker runs from there).
function Get-Leftover {
  Get-CimInstance Win32_Process | Where-Object {
    $program = $_.ExecutablePath
    $program -and @($roots | Where-Object { $program.StartsWith($_, [StringComparison]::OrdinalIgnoreCase) }).Count -gt 0
  }
}

# A WinForms window that takes dropped files, on a thread of its own with its message loop: the control that shows
# whether this runner can drop a file at all. WindowFinder lists a process's visible top-level windows.
$probeSource = @'
using System;
using System.Collections.Generic;
using System.Runtime.InteropServices;
using System.Text;
using System.Threading;
using System.Windows.Forms;

public sealed class DropProbe
{
    private readonly ManualResetEvent ready = new ManualResetEvent(false);
    private readonly ManualResetEvent done = new ManualResetEvent(false);
    private readonly List<string> dropped = new List<string>();
    private readonly object gate = new object();
    private Form form;
    private string failure = "";
    public IntPtr Handle;

    // "" once the window is shown, else why not.
    public string Start(int timeoutMs)
    {
        Thread thread = new Thread(Run);
        thread.SetApartmentState(ApartmentState.STA);
        thread.IsBackground = true;
        thread.Start();
        if (!ready.WaitOne(timeoutMs)) return "the window did not open within " + timeoutMs + " ms";
        return failure;
    }

    private void Run()
    {
        try
        {
            form = new Form();
            form.Text = "DayCube drop probe";
            form.StartPosition = FormStartPosition.Manual;
            form.SetBounds(40, 40, 360, 240);
            form.TopMost = true;
            form.AllowDrop = true;
            form.DragEnter += OnDrag;
            form.DragOver += OnDrag;
            form.DragDrop += OnDrop;
            form.Shown += delegate { Handle = form.Handle; ready.Set(); };
            Application.Run(form);
        }
        catch (Exception e)
        {
            failure = e.GetType().Name + ": " + e.Message;
            ready.Set();
        }
        finally
        {
            done.Set();
        }
    }

    private static void OnDrag(object sender, DragEventArgs e)
    {
        e.Effect = e.Data.GetDataPresent(DataFormats.FileDrop) ? DragDropEffects.Copy : DragDropEffects.None;
    }

    private void OnDrop(object sender, DragEventArgs e)
    {
        string[] files = e.Data.GetData(DataFormats.FileDrop) as string[];
        if (files == null) return;
        lock (gate) { dropped.AddRange(files); }
    }

    public string[] Dropped()
    {
        lock (gate) { return dropped.ToArray(); }
    }

    public bool Close(int timeoutMs)
    {
        Form open = form;
        if (open != null && open.IsHandleCreated) open.BeginInvoke(new MethodInvoker(delegate { open.Close(); }));
        return done.WaitOne(timeoutMs);
    }
}

public static class WindowFinder
{
    private delegate bool EnumWindowsProc(IntPtr window, IntPtr parameter);

    [DllImport("user32.dll")] private static extern bool EnumWindows(EnumWindowsProc callback, IntPtr parameter);
    [DllImport("user32.dll")] private static extern uint GetWindowThreadProcessId(IntPtr window, out uint processId);
    [DllImport("user32.dll")] private static extern bool IsWindowVisible(IntPtr window);
    [DllImport("user32.dll", CharSet = CharSet.Unicode)] private static extern int GetWindowTextLength(IntPtr window);
    [DllImport("user32.dll", CharSet = CharSet.Unicode)] private static extern int GetWindowText(IntPtr window, StringBuilder text, int capacity);

    // Each visible top-level window of the process, as "<handle>" TAB "<title>".
    public static string[] Visible(int processId)
    {
        List<string> found = new List<string>();
        EnumWindows(delegate (IntPtr window, IntPtr parameter)
        {
            uint owner;
            GetWindowThreadProcessId(window, out owner);
            if (owner == (uint)processId && IsWindowVisible(window))
            {
                StringBuilder title = new StringBuilder(GetWindowTextLength(window) + 1);
                GetWindowText(window, title, title.Capacity);
                found.Add(window.ToInt64() + "\t" + title);
            }
            return true;
        }, IntPtr.Zero);
        return found.ToArray();
    }
}
'@

try {
  # 0. The two C# sources, compiled before anything is downloaded.
  Add-Type -AssemblyName System.Windows.Forms, System.Drawing
  try {
    if (-not $NoDrag) {   # the drop helpers are not needed (or compiled) where the mouse is left alone
      Add-Type -Path (Join-Path $PSScriptRoot 'DropFile.cs') -ReferencedAssemblies System.Windows.Forms
      Add-Type -TypeDefinition $probeSource -ReferencedAssemblies System.Windows.Forms, System.Drawing
    }
  } catch {
    Fail "the drop helpers did not compile: $($_.Exception.Message)"
  }

  # The installed app: -Exe, else its uninstall entry (the installer's folder may be the owner's choice), else the
  # per-user folders and a search, as smoke-test.ps1 finds it. Every place looked at is kept for the failure line.
  $looked = @()
  $appExe = $null
  $foundBy = ''
  if ($exeGiven) {
    $looked += "-Exe $exeGiven"
    if (Test-Path -LiteralPath $exeGiven -PathType Leaf) { $appExe = Get-Item -LiteralPath $exeGiven; $foundBy = '-Exe parameter' }
  }
  if (-not $appExe) {
    foreach ($key in @('HKCU:\Software\Microsoft\Windows\CurrentVersion\Uninstall\*',
        'HKLM:\Software\Microsoft\Windows\CurrentVersion\Uninstall\*',
        'HKLM:\Software\WOW6432Node\Microsoft\Windows\CurrentVersion\Uninstall\*')) {
      $looked += "uninstall entries $key"
      foreach ($entry in @(Get-ItemProperty -Path $key -ErrorAction SilentlyContinue | Where-Object { $_.DisplayName -eq 'DayCube' })) {
        $folders = @()
        if ($entry.InstallLocation) { $folders += ([string]$entry.InstallLocation).Trim('"').Trim() }
        foreach ($command in @($entry.DisplayIcon, $entry.UninstallString)) {
          if ($command) {
            # "C:\x\uninstall.exe" /S, C:\x\DayCube.exe,0: the program's path, without quotes or arguments
            $text = ([string]$command).Trim()
            if ($text.StartsWith('"')) { $path = $text.Substring(1).Split('"')[0] }
            else { $path = ($text -replace '(?i)^(.*?\.exe).*$', '$1') }
            $folders += (Split-Path -Parent $path)
          }
        }
        foreach ($folder in $folders) {
          if ($folder -and (Test-Path -LiteralPath (Join-Path $folder 'DayCube.exe'))) {
            $appExe = Get-Item -LiteralPath (Join-Path $folder 'DayCube.exe')
            $foundBy = "uninstall entry $($entry.PSPath -replace '^.*::', '')"
            break
          }
        }
        if ($appExe) { break }
      }
      if ($appExe) { break }
    }
  }
  if (-not $appExe) {
    $candidates = @("$env:LOCALAPPDATA\DayCube\DayCube.exe", "$env:LOCALAPPDATA\Programs\DayCube\DayCube.exe")
    $looked += $candidates
    $appExe = $candidates | Where-Object { Test-Path $_ } | ForEach-Object { Get-Item $_ } | Select-Object -First 1
    if ($appExe) { $foundBy = 'per-user install folder' }
  }
  if (-not $appExe) {
    $looked += "a search of $env:LOCALAPPDATA to depth 3"
    $appExe = Get-ChildItem -Path "$env:LOCALAPPDATA" -Filter 'DayCube.exe' -Recurse -Depth 3 -ErrorAction SilentlyContinue | Select-Object -First 1
    if ($appExe) { $foundBy = 'search of LOCALAPPDATA' }
  }
  if (-not $appExe) { Fail "DayCube.exe was not found; looked at: $($looked -join '; '). Install the app, or pass -Exe <path to DayCube.exe>" }
  $result['app_found'] = [ordered]@{ exe = $appExe.FullName; by = $foundBy; looked = $looked }
  Write-Host "Found $($appExe.FullName) by: $foundBy"
  $installDir = $appExe.DirectoryName
  $appData = Join-Path $env:LOCALAPPDATA 'app.daycube.desktop'
  $packLog = Join-Path $appData 'packs\poses.log'
  # The trainer (Brush) is unpacked by the pack's fetch into the tools folder: it must not outlive the app either.
  $roots = @(($installDir.TrimEnd('\') + '\'), ((Join-Path $appData 'packs').TrimEnd('\') + '\'),
    ((Join-Path $env:LOCALAPPDATA 'DayCube\tools').TrimEnd('\') + '\'))
  Write-Host "Installed at $installDir"

  # 1. The app, on a new empty vault, with no pack installed by the script.
  $temp = if ($env:RUNNER_TEMP) { $env:RUNNER_TEMP } else { [IO.Path]::GetTempPath() }
  $vault = Join-Path $temp 'daycube-video-vault'
  if (Test-Path -LiteralPath $vault) { Remove-Item -Recurse -Force -LiteralPath $vault }
  New-Item -ItemType Directory -Force -Path $vault | Out-Null
  $report = Join-Path $Out 'selftest.json'
  # A second run into the same $Out must not take the first run's files for its own (log.txt is the caller's Tee: kept).
  foreach ($old in @('selftest.json', 'video-test.json', 'window-requests.json', 'worlds.json', 'worlds-evidence.json', 'world.png', 'poses.log', 'poses.state',
      'install-pack.txt', 'install-pack.err', 'taskkill-close.txt', 'taskkill-close.err', 'taskkill-force.txt', 'taskkill-force.err')) {
    Remove-Item -Force -LiteralPath (Join-Path $Out $old) -ErrorAction SilentlyContinue
  }
  Remove-Item -Recurse -Force -LiteralPath (Join-Path $Out 'vault-logs') -ErrorAction SilentlyContinue
  $launched = Get-Date
  $clock = [Diagnostics.Stopwatch]::StartNew()
  $app = Start-Process -FilePath $appExe.FullName -PassThru `
    -ArgumentList '--self-test', '--vault', "`"$vault`"", '--report', "`"$report`"", '--hold', "$holdSeconds", '--no-capture'
  $deadline = (Get-Date).AddMinutes(8)
  # The report counts only if it was written after the launch.
  function Test-Report { (Test-Path -LiteralPath $report) -and ((Get-Item -LiteralPath $report).LastWriteTime -gt $launched) }
  while (-not (Test-Report) -and -not $app.HasExited -and (Get-Date) -lt $deadline) { Start-Sleep -Seconds 2 }
  if (-not (Test-Report)) {
    $why = if ($app.HasExited) { "DayCube exited with $($app.ExitCode)" } else { 'no report within 8 minutes' }
    Fail "no self-test report: $why"
  }
  $selftest = $null
  for ($i = 0; $i -lt 10 -and -not $selftest; $i++) {
    try { $selftest = [IO.File]::ReadAllText($report) | ConvertFrom-Json } catch { Start-Sleep -Seconds 1 }
  }
  if (-not $selftest) { Fail 'the self-test report cannot be read' }
  if (-not $selftest.pass) { Fail "the self-test failed: $($selftest.problems -join '; ')" }
  if (-not $selftest.port) { Fail 'the self-test report has no port' }
  $port = [int]$selftest.port
  $tokenFile = Join-Path $vault '.token'
  $token = $null
  $until = (Get-Date).AddSeconds(30)
  while (-not $token -and (Get-Date) -lt $until) {
    try { $token = [IO.File]::ReadAllText($tokenFile).Trim() } catch { Start-Sleep -Seconds 1 }
    if (-not $token) { Start-Sleep -Seconds 1 }
  }
  if (-not $token) { Fail "the vault token did not appear within 30 s: $tokenFile" }
  $headers = @{ Authorization = "Bearer $token" }
  $result['app'] = [ordered]@{ ready_s = Get-Seconds $clock; self_test_s = $selftest.seconds; port = $port; vault = $vault }
  Write-Host "App up on port $port after $($result['app'].ready_s) s"

  # The window's GPU, as its own probe read it (WebGL's renderer) and the interval between its animation frames, from the
  # self-test's report. The app asks WebView2 for the high-performance GPU (--force_high_performance_gpu, docs/desktop.md):
  # on a PC with two, this line says whether it got it. Neither is a failure here: a runner has no GPU, a hidden window draws
  # no frames (the numbers are then null), and the report of an older app has no such fields at all.
  $gpuName = [string]$selftest.webgl_renderer
  $gpuClass = Get-GpuClass $gpuName
  $result['window_gpu'] = [ordered]@{
    renderer = $selftest.webgl_renderer; class = $gpuClass
    frame_ms_median = $selftest.frame_ms_median; frame_ms_p95 = $selftest.frame_ms_p95; frames = $selftest.frames
  }
  $gpuText = if ($gpuName) { "$gpuName ($gpuClass)" } else { 'no renderer reported' }
  $frameText = if ($null -ne $selftest.frame_ms_median) {
    'frames median {0} ms, p95 {1} ms ({2})' -f (Format-Ms $selftest.frame_ms_median), (Format-Ms $selftest.frame_ms_p95), $selftest.frames
  } elseif ($null -ne $selftest.frames) {
    "no frame times ($($selftest.frames) frames counted, two are needed; a hidden or minimised window draws none)"
  } else {
    'no frame report'
  }
  $gpuLine = "window GPU: $gpuText; $frameText"
  Write-Host $gpuLine
  Save-Result

  # 2. Is a real drop possible here? The control: a plain window that takes files, dropped on with the same code.
  if ($NoDrag) {
    $oleOk = $false
    $result['ole_ok'] = $false
    $result['os_drop'] = 'skipped: -NoDrag'
    Write-Host "os_drop: $($result['os_drop'])"
  } else {
  $probe = New-Object DropProbe
  $why = $probe.Start(20000)
  if ($why) {
    $oleOk = $false
    $oleNote = "the control window failed: $why"
    $oleResult = ''
    $received = @()
  } else {
    $oleResult = [DropFile]::Drop($probe.Handle, $Video, 20000)
    Start-Sleep -Seconds 1
    $received = @($probe.Dropped())
    $oleOk = ($received.Count -eq 1 -and [string]::Equals($received[0], $Video, [StringComparison]::OrdinalIgnoreCase))
    $oleNote = "DropFile said: $oleResult; the control received: $($received -join ', ')"
  }
  $probeClosed = $probe.Close(5000)   # a drag thread stuck in OLE can hold the control window's thread too
  if (-not $probeClosed) { Write-Host 'The control window did not close in 5 s' }
  $result['ole_ok'] = $oleOk
  # DropFile ends every result with its evidence: [SendInput ..., cursor ..., foreground ..., OLE callback counts].
  $evidence = if ($oleResult -match '(\[SendInput[^\]]*\])') { $Matches[1] } else { '' }
  $result['ole'] = [ordered]@{ drop = $oleResult; received = $received; evidence = $evidence; probe_closed = $probeClosed }
  if ($oleOk) {
    $result['os_drop'] = 'tested: the video was dropped on the window as Explorer drops it'
  } else {
    $result['os_drop'] = "not testable on this runner: $oleNote"
    Write-Host "os_drop: $($result['os_drop'])"
  }
  }
  Save-Result

  # 3. The pack. Not installed: the dropped video must wait for it. Installed: the depth models the API keeps loaded must be
  # ready before the drop, as they always were.
  $pack = Get-JsonOrNull '/api/packs/poses'
  if (-not $pack) { Fail 'GET /api/packs/poses did not answer' }
  $packWaits = -not $pack.installed
  $depth = $null
  $result['pack'] = [ordered]@{
    label = $pack.label; size_gb = $pack.size_gb; can_install = $pack.can_install
    already_installed = [bool]$pack.installed; installing_at_start = [bool]$pack.installing
  }
  if ($packWaits) {
    if (-not $pack.can_install) { Fail "GET /api/packs/poses says the API cannot ask the app to install the pack (can_install is false): $($pack | ConvertTo-Json -Compress)" }
    Write-Host "The $($pack.label) pack is not installed (about $($pack.size_gb) GB): the dropped video must wait for it"
  } else {
    Write-Host "pack already installed: the $($pack.label) pack is there; straight to the drop"
    # The depth models are kept loaded by the API: drop only once they are ready (load, then a warm-up of three shapes).
    $depthClock = [Diagnostics.Stopwatch]::StartNew()
    while ($true) {
      $health = Get-JsonOrNull '/api/health'
      $depth = if ($health) { $health.depth } else { $null }
      if ($depth -and $depth.state -eq 'ready') { break }
      if ($depth -and $depth.state -eq 'failed') { Fail "the depth models failed to load: $($depth.error)" }
      if ($app.HasExited) { Fail "DayCube exited (code $($app.ExitCode)) while the depth models loaded" }
      if ($depthClock.Elapsed.TotalMinutes -gt 10) { Fail "the depth models were not ready after 10 minutes (state: $($depth.state))" }
      Start-Sleep -Seconds 2
    }
    $result['depth'] = [ordered]@{ wait_s = Get-Seconds $depthClock; load_s = $depth.load_s; warm_s = $depth.warm_s; device = $depth.device }
    Write-Host "Depth models ready on $($depth.device): load $($depth.load_s) s, warm-up $($depth.warm_s) s"
  }
  Save-Result

  # 4. The drop.
  if ($oleOk) {
    # 4a. The window must take it: the page's drop handler, WebView2 (not Tauri) handling file drops, and the
    # injected token, together.
    $main = $null
    $windows = @()
    for ($i = 0; $i -lt 30 -and -not $main; $i++) {
      $windows = @([WindowFinder]::Visible($app.Id))
      $main = $windows | Where-Object { ($_ -split "`t", 2)[1] -ceq 'DayCube' } | Select-Object -First 1
      if (-not $main) { Start-Sleep -Seconds 1 }
    }
    if (-not $main) { Fail "DayCube has no visible window titled DayCube (its windows: $($windows -join ' | '))" }
    $parts = $main -split "`t", 2
    $handle = [IntPtr][long]$parts[0]
    $result['window'] = [ordered]@{ title = $parts[1]; handle = [long]$parts[0]; windows = $windows }
    Write-Host "Dropping on the window '$($parts[1])' (handle $($parts[0]))"

    $clock = [Diagnostics.Stopwatch]::StartNew()
    $attempts = @()
    for ($nth = 1; $nth -le 2; $nth++) {   # a second drop only after a cancelled one: nothing reached the page
      $outcome = [DropFile]::Drop($handle, $Video, 30000)
      $attempts += $outcome
      Write-Host "Drop ${nth}: $outcome"
      if ($outcome -like 'dropped*') { break }
    }
    $post = $null
    $seen = $null
    $until = (Get-Date).AddSeconds(60)
    do {
      $seen = Get-JsonOrNull '/__selftest'
      $post = @($seen.requests) | Where-Object {
        $_.method -eq 'POST' -and $_.path -eq '/api/videos' -and $_.bearer -eq $true -and $_.status -eq 202
      } | Select-Object -First 1
      if (-not $post) { Start-Sleep -Seconds 1 }
    } while (-not $post -and (Get-Date) -lt $until)
    if ($seen) { Write-Text (Join-Path $Out 'window-requests.json') ($seen | ConvertTo-Json -Depth 5) }
    $result['drop'] = [ordered]@{ how = 'OLE drop on the window'; attempts = $attempts; post_seen_s = $null }
    if (-not $post) {
      $posts = @($seen.requests) | Where-Object { $_.method -eq 'POST' } | ForEach-Object { "$($_.method) $($_.path) bearer=$($_.bearer) status=$($_.status)" }
      Fail "the window did not take the drop (DropFile: $($attempts -join ' | '); POSTs the window made: $($posts -join '; '))"
    }
    $result['drop']['post_seen_s'] = Get-Seconds $clock
    Write-Host "The window sent the video: POST /api/videos, token, 202, after $($result['drop']['post_seen_s']) s"

    # The job's id is not in the POST's answer, which only the window reads: it is in the window's own next requests, which
    # ask after the job (GET /api/jobs/<id>) every second.
    $jobId = $null
    $until = (Get-Date).AddSeconds(30)
    do {
      $seen = Get-JsonOrNull '/__selftest'
      foreach ($entry in @($seen.requests)) {
        if (-not $jobId -and $entry.method -eq 'GET' -and $entry.path -match '^/api/jobs/([0-9a-f]{32})$') { $jobId = $Matches[1] }
      }
      if (-not $jobId) { Start-Sleep -Seconds 1 }
    } while (-not $jobId -and (Get-Date) -lt $until)
    if (-not $jobId) { Fail 'the window sent the video but did not ask after its job (no GET /api/jobs/<id> in its requests within 30 s)' }
    $result['drop']['job_id'] = $jobId
    Write-Host "The window's job: $jobId"
  } else {
    # 4b. As the page would: the same request, with the token. The job is followed below, as it is after a window's drop.
    $name = [IO.Path]::GetFileName($Video)
    $modified = ([DateTimeOffset](Get-Item -LiteralPath $Video).LastWriteTimeUtc).ToUnixTimeMilliseconds()
    $uri = "http://127.0.0.1:$port/api/videos?name=$([uri]::EscapeDataString($name))&modified=$modified"
    $clock = [Diagnostics.Stopwatch]::StartNew()
    $reply = Invoke-WebRequest -UseBasicParsing -Method Post -Uri $uri -InFile $Video -ContentType 'video/mp4' -Headers $headers -TimeoutSec 600
    if ($reply.StatusCode -ne 202) { Fail "POST /api/videos answered $($reply.StatusCode), not 202" }
    $jobId = ($reply.Content | ConvertFrom-Json).job_id
    if (-not $jobId) { Fail "POST /api/videos gave no job id: $($reply.Content)" }
    Write-Host "Job $jobId, after $(Get-Seconds $clock) s"
    $result['drop'] = [ordered]@{ how = 'POST /api/videos with the token'; job_id = $jobId }
  }
  Save-Result

  # 5. The job. Where the pack was missing it must wait: queued, with the pack named, the pack not installed. Then the install
  # is asked for as the viewer's Install button asks, and the job is followed through the install ($installLimitMinutes minutes at
  # most) and then its scan ($scanLimitMinutes minutes at most) to the end. $clock is the scan's own from here: it
  # starts again when the job leaves its wait.
  $installSeconds = $null
  $leftWait = -not $packWaits
  $deadline = (Get-Date).AddMinutes($scanLimitMinutes)
  if ($packWaits) {
    $held = $null
    $until = (Get-Date).AddSeconds(60)
    do {
      $job = Get-JsonOrNull "/api/jobs/$jobId"
      if ($job -and $job.status -eq 'failed') { Fail "the video was refused where it should have waited for its pack: $($job.message)" }
      if ($job -and $job.status -eq 'queued' -and $job.waiting -eq 'poses') { $held = $job }
      elseif ($job -and ($job.status -ne 'queued' -or -not $job.waiting)) {
        Fail "the video was not held for its pack: the job is $($job.status), '$($job.message)', waiting=$($job.waiting)"
      }
      if (-not $held) { Start-Sleep -Seconds 1 }
    } while (-not $held -and (Get-Date) -lt $until)
    if (-not $held) { Fail 'the job did not answer within 60 s of the drop' }
    $again = Get-JsonOrNull '/api/packs/poses'
    if (-not $again) { Fail 'GET /api/packs/poses did not answer while the job waited' }
    if ($again.installed) { Fail 'GET /api/packs/poses says installed while the job waits for the pack' }
    $result['wait'] = [ordered]@{
      job_status = $held.status; job_waiting = $held.waiting; job_message = $held.message
      pack_installed = [bool]$again.installed; pack_installing = [bool]$again.installing; pack_can_install = $again.can_install
    }
    Write-Host "The job waits for the pack, as it must: $($held.status), waiting=$($held.waiting), '$($held.message)'"
    Save-Result

    # Install, as the button does. Already running (an install the app began): wait for that one.
    $clock = [Diagnostics.Stopwatch]::StartNew()
    $deadline = (Get-Date).AddMinutes($installLimitMinutes)
    if ($again.installing) {
      Write-Host 'The pack is installing already: waiting for that install'
    } else {
      $asked = Invoke-WebRequest -UseBasicParsing -Method Post -Uri "http://127.0.0.1:$port/api/packs/poses/install" -Headers $headers -TimeoutSec 30
      if ($asked.StatusCode -ne 202) { Fail "POST /api/packs/poses/install answered $($asked.StatusCode), not 202" }
      Write-Host 'POST /api/packs/poses/install: 202'
    }
  }

  $messages = @()
  $last = $null
  $errors = 0
  $sawInstalling = [bool]$packWaits -and [bool]$again.installing
  $beat = Get-Date
  while ($true) {
    $job = Get-JsonOrNull "/api/jobs/$jobId"
    if (-not $job) {
      $errors++
      if ($errors -gt 5) { Fail "GET /api/jobs/$jobId did not answer six times in a row" }
    } else {
      $errors = 0
      if ($job.message -ne $last) {
        $last = $job.message
        $messages += [pscustomobject]@{ s = Get-Seconds $clock; status = $job.status; message = $job.message }
        Write-Host ('{0,6:N0} s  {1}  {2}' -f $clock.Elapsed.TotalSeconds, $job.status, $job.message)
      }
      if ($job.status -eq 'failed') { Fail "the scan failed: $($job.message)" }
      if (-not $leftWait -and -not $job.waiting) {
        # The pack is in and the job has been let go: the install is over, and the scan's clock starts here.
        $leftWait = $true
        $installSeconds = Get-Seconds $clock
        $clock.Restart()
        $deadline = (Get-Date).AddMinutes($scanLimitMinutes)
        Write-Host "The job left its wait $installSeconds s after the install was asked for"
      }
      if ($job.status -eq 'complete') { break }
    }
    if (-not $leftWait) {
      # Still waiting: how the install is going. A failure is the pack's own and ends the test at once, with its log; a
      # "failed" left by an earlier install counts only once this one has been seen to run.
      $now = Get-JsonOrNull '/api/packs/poses'
      if ($now) {
        if ($now.installing) { $sawInstalling = $true }
        if ($now.failed -and -not $now.installing -and $sawInstalling) {
          Fail "the pack did not install: $($now.failed); the log's last lines: $(@($now.log) -join ' | ')"
        }
        if (((Get-Date) - $beat).TotalSeconds -ge 30) {
          $beat = Get-Date
          Write-Host ('Installing the pack, {0:N0} s: {1}' -f $clock.Elapsed.TotalSeconds, $(if ($now.log) { @($now.log)[-1] } else { '' }))
        }
      }
    }
    if ($app.HasExited) { Fail "DayCube exited (code $($app.ExitCode)) while the job ran" }
    if ((Get-Date) -gt $deadline) {
      if ($leftWait) { Fail "the scan did not finish in $scanLimitMinutes minutes (last message: $last)" }
      Fail "the pack was not installed and the job let go in $installLimitMinutes minutes (last message: $last)"
    }
    Start-Sleep -Seconds 2
  }
  $result['drop']['job_messages'] = $messages
  $result['drop']['job_s'] = Get-Seconds $clock
  $packInstallS = $null
  if ($job.timeline) { $packInstallS = $job.timeline.pack_install_s }
  if ($packWaits) {
    if ($null -eq $packInstallS) { Fail "the job's timeline has no pack_install_s although it waited for the pack ($($job.timeline | ConvertTo-Json -Compress))" }
    $health = Get-JsonOrNull '/api/health'
    $depth = if ($health) { $health.depth } else { $null }
    $result['pack']['install_s'] = $installSeconds
    $result['pack']['pack_install_s'] = $packInstallS
    $result['pack']['pack_mb'] = Get-FolderMb (Join-Path $appData 'packs\poses')
    $result['pack']['models_mb'] = Get-FolderMb (Join-Path $appData 'cache\huggingface')
    # A plain string from .NET, not Get-Content's: in Windows PowerShell 5.1 that one carries PSPath/PSDrive/PSProvider note
    # properties, which ConvertTo-Json follows into an object graph that never ends. Its fields are stored, not its text.
    $stateFile = Join-Path $appData 'packs\poses.state'
    $result['pack']['state'] = $null
    if (Test-Path -LiteralPath $stateFile) {
      $stateJson = $null
      try { $stateJson = [IO.File]::ReadAllText($stateFile) | ConvertFrom-Json } catch { $stateJson = $null }
      if ($stateJson) { $result['pack']['state'] = [string]$stateJson.state; $result['pack']['state_at'] = [long]$stateJson.at }
    }
    $result['depth'] = [ordered]@{ load_s = $depth.load_s; warm_s = $depth.warm_s; device = $depth.device; state = $depth.state }
    Write-Host ("Pack installed: asked {0:N0} s before the job left its wait (the app's own count: {1} s), {2} MB of environment, {3} MB of models" -f `
        $installSeconds, $packInstallS, $result['pack'].pack_mb, $result['pack'].models_mb)
  }
  Save-Result

  # 6. The world: the job is complete, so it is there; $clock counts from the scan's start (the end of the wait, if there was one).
  $beat = Get-Date
  $world = Find-World
  while (-not $world) {
    if ($app.HasExited) { Fail "DayCube exited (code $($app.ExitCode)) before the scan's moment was in the vault" }
    if ($clock.Elapsed.TotalMinutes -gt $scanLimitMinutes) {
      $days = @(Get-ChildItem -LiteralPath $vault -Directory -ErrorAction SilentlyContinue | ForEach-Object { $_.Name }) -join ', '
      Fail "no moment under $day with a mesh and its frames after $scanLimitMinutes minutes (days in the vault: $days)"
    }
    if (((Get-Date) - $beat).TotalSeconds -ge 30) {
      $beat = Get-Date
      Write-Host ('Waiting for the world: {0:N0} s since the scan began' -f $clock.Elapsed.TotalSeconds)
    }
    Start-Sleep -Seconds 2
    $world = Find-World
  }
  $worldSeconds = Get-Seconds $clock
  $mesh = $world.Scene.mesh
  $keyframes = $null
  $meta = Join-Path $world.Folder 'capture\capture.json'
  if (Test-Path -LiteralPath $meta) { $keyframes = (Get-Content -LiteralPath $meta -Raw | ConvertFrom-Json).keyframes }
  if (-not $keyframes -and $world.Scene.splat.dataset) { $keyframes = $world.Scene.splat.dataset.frames }

  # The upload is removed when the scan ends: wait for that, then it must be empty.
  $inbox = Join-Path $vault 'inbox\videos'
  $until = (Get-Date).AddSeconds(120)
  while ((Test-Path -LiteralPath $inbox) -and @(Get-ChildItem -LiteralPath $inbox -Force -ErrorAction SilentlyContinue).Count -gt 0 -and (Get-Date) -lt $until) {
    Start-Sleep -Seconds 2
  }
  if ((Test-Path -LiteralPath $inbox) -and @(Get-ChildItem -LiteralPath $inbox -Force -ErrorAction SilentlyContinue).Count -gt 0) {
    $left = @(Get-ChildItem -LiteralPath $inbox -Recurse -Force | ForEach-Object { $_.FullName }) -join ', '
    Fail "inbox\videos still holds the upload after the scan: $left"
  }

  # The worlds list. The API lists a scan where it can read the moment's scene.json and meta.json, and the track job that follows a
  # scan on a GPU rewrites scene.json: so the list is asked again every $worldsPollS s for up to $worldsWaitS s. Every ask is kept
  # (its text and when), and the result says how many it took and whether the first one listed the scan.
  $worldsClock = [Diagnostics.Stopwatch]::StartNew()
  $asks = @()
  $worldList = @()
  $listed = $null
  while ($true) {
    $answer = Get-WorldsAnswer
    $worldList = @($answer.List)
    $listed = $worldList | Where-Object { $_.kind -eq 'scan' -and $_.date -eq $day -and $_.id -eq $world.Moment } | Select-Object -First 1
    $asks += [pscustomobject]@{
      ask = $asks.Count + 1; s = Get-Seconds $worldsClock; listed = [bool]$listed
      worlds = $worldList.Count; error = $answer.Error; text = $answer.Text
    }
    if ($listed -or $worldsClock.Elapsed.TotalSeconds -ge $worldsWaitS -or $app.HasExited) { break }
    Start-Sleep -Seconds $worldsPollS
  }
  $worldsWaitedS = Get-Seconds $worldsClock
  Write-Text (Join-Path $Out 'worlds.json') (ConvertTo-Json -InputObject $worldList -Depth 5)
  $worldsListed = [ordered]@{
    found = [bool]$listed; asks = $asks.Count; waited_s = $worldsWaitedS; first_ask_listed = [bool]$asks[0].listed
    poll_s = $worldsPollS; wait_limit_s = $worldsWaitS
  }
  $result['world'] = [ordered]@{ moment = $world.Moment; listed = $worldsListed }
  Save-Result
  if (-not $listed) {
    $found = if ($worldList.Count -gt 0) { @($worldList | ForEach-Object { "$($_.kind) $($_.date) $($_.id)" }) -join '; ' } else { 'nothing' }
    $why = "GET /api/worlds lists no scan for the moment $($world.Moment) on $day after $($asks.Count) asks over $worldsWaitedS s (it lists: $found)"
    if ($asks[$asks.Count - 1].error) { $why += "; the last ask failed: $($asks[$asks.Count - 1].error)" }
    if ($app.HasExited) { $why += "; DayCube exited (code $($app.ExitCode))" }
    Save-WorldsEvidence $world $asks $jobId $worldsWaitedS
    Fail "$why; $(Join-Path $Out 'worlds-evidence.json') says why"
  }
  if ($asks.Count -gt 1) {
    Write-Host "::warning::GET /api/worlds did not list the scan on its first ask: it did on ask $($asks.Count), $worldsWaitedS s later"
  } else {
    Write-Host "GET /api/worlds listed the scan on its first ask"
  }
  $result['world'] = [ordered]@{
    moment        = $world.Moment
    listed        = $worldsListed
    title         = $listed.title
    seconds       = $worldSeconds
    triangles     = $mesh.triangles
    fused_frames  = $mesh.fused_frames
    mesh_frames   = $mesh.frames.count
    keyframes     = $keyframes
    mesh_seconds  = $mesh.seconds
    mesh_ground   = $mesh.ground
    mesh_check    = $mesh.check
  }
  Write-Host ('The world, {0:N0} s after the scan began: {1:N0} triangles, {2} fused frames, {3} frames for its colour, {4} keyframes' -f `
      $worldSeconds, $mesh.triangles, $mesh.fused_frames, $mesh.frames.count, $keyframes)
  Save-Result

  # The scan's latency, from the line the API appended to logs\scans.jsonl (the viewer's first_3d_ms, in a later line,
  # arrives after the job ended: wait a little for it where the drop went through the window).
  # The owner asked for a dropped video to show in 3D within 3 s: on a GPU that is a failure, on a cpu only recorded.
  # The scan's own times: the log's marks count from the POST, and a video that waited for its pack was let go at
  # timeline.admitted_ms (the viewer's first_3d_ms restarts there too).
  # The depth models of a PC that had the pack are loaded before the drop. Where the pack was installed for the video they
  # start when the pack is in, with the scan: the first frame cannot come before they are loaded and warmed (the depth's
  # load_s and warm_s), so the bound is 3 s after that.
  $boundMs = 3000
  $scanLog = Join-Path $vault 'logs\scans.jsonl'
  $scanLine = $null
  $first3d = $null
  $until = (Get-Date).AddSeconds(30)
  do {
    $entries = @()
    if (Test-Path -LiteralPath $scanLog) {
      foreach ($text in @(Get-Content -LiteralPath $scanLog -ErrorAction SilentlyContinue)) {
        try { $entries += ($text | ConvertFrom-Json) } catch { continue }
      }
    }
    $at = -1
    for ($i = 0; $i -lt $entries.Count; $i++) { if ($entries[$i].timeline) { $at = $i } }
    if ($at -ge 0) {
      $scanLine = $entries[$at]
      $first3d = $scanLine.timeline.first_3d_ms
      for ($i = $at + 1; $i -lt $entries.Count; $i++) { if ($null -ne $entries[$i].first_3d_ms) { $first3d = $entries[$i].first_3d_ms } }
    }
    $needs3d = $oleOk -and $null -eq $first3d
    if ($scanLine -and -not $needs3d) { break }
    Start-Sleep -Seconds 2
  } while ((Get-Date) -lt $until)
  if (-not $scanLine) { Fail "logs\scans.jsonl has no scan line with a timeline ($scanLog)" }
  $timeline = $scanLine.timeline
  $admittedMs = 0
  if ($null -ne $timeline.admitted_ms) { $admittedMs = [double]$timeline.admitted_ms }
  $sinceScan = { param($v) if ($null -eq $v) { $null } else { [math]::Round([double]$v - $admittedMs) } }
  $firstLive = & $sinceScan $timeline.first_live_ms
  $firstWindow = & $sinceScan $timeline.first_window_ms
  $completeMs = & $sinceScan $timeline.complete_ms
  if ($packWaits) {
    $coldMs = 0
    if ($depth -and $null -ne $depth.load_s) { $coldMs += 1000 * [double]$depth.load_s }
    if ($depth -and $null -ne $depth.warm_s) { $coldMs += 1000 * [double]$depth.warm_s }
    $boundMs = 3000 + [math]::Round($coldMs)
    $result['pack']['pack_install_s'] = $timeline.pack_install_s
  }
  $device = if ($scanLine.device) { $scanLine.device } else { $depth.device }
  $modelCall = if ($null -ne $scanLine.model_call_s) { $scanLine.model_call_s } else { $timeline.model_call_s }
  $onGpu = [bool]$device -and $device -ne 'cpu'   # an unknown device is not bound
  $result['latency'] = [ordered]@{
    device = $device; bound_ms = $(if ($onGpu) { $boundMs } else { $null }); first_live_ms = $firstLive
    first_window_ms = $firstWindow; complete_ms = $completeMs; first_3d_ms = $first3d
    waited_for_pack = [bool]$packWaits; admitted_ms = $timeline.admitted_ms; pack_install_s = $timeline.pack_install_s
    model_call_s = $modelCall; through_the_window = $oleOk; line = $scanLine
  }
  $shown = { param($v) if ($null -eq $v) { 'n/a' } else { "$v" } }
  $latencyLine = 'latency: first 3D {0} ms ({1}), first live {2} ms, first window {3} ms, world {4} s, device {5}' -f `
    (& $shown $first3d), $(if ($onGpu) { "bound $boundMs ms on a GPU" } else { 'not bound on cpu' }), (& $shown $firstLive),
    (& $shown $firstWindow), $result['world'].seconds, $device
  Write-Host $latencyLine
  Save-Result
  if ($onGpu) {
    if ($oleOk) {
      if ($null -eq $first3d) { Fail "the viewer reported no first_3d_ms for the drop ($latencyLine)" }
      if ($first3d -ge $boundMs) { Fail "first 3D took $first3d ms, the bound is $boundMs ms ($latencyLine)" }
    } elseif ($null -eq $firstLive -or $firstLive -ge $boundMs) {
      Fail "first live took $firstLive ms, the bound is $boundMs ms ($latencyLine)"
    }
  }

  # 6a. The painting. Where the "Imagined views" pack is installed (GET /api/packs/painter) and the depth models run on a GPU, the
  # scan queued a painting (kind imagine) that runs after the track and before the training, which trains on what it painted; it is
  # followed to its end, up to $imagineWaitS s. Without the pack it is recorded as "no pack". Not a failure: no job (no GPU, as on
  # CI), and a job still running at the limit (said in the result). A job that fails is.
  $imagine = [ordered]@{ status = 'no pack' }
  $painterPack = Get-JsonOrNull '/api/packs/painter'
  if ($painterPack -and $painterPack.installed) {
    $imagine = [ordered]@{ status = 'none'; seconds = $null; sampler = $null; steps = $null; painted_share = $null; peak_gb = $null
      waited_s = 0; wait_limit_s = $imagineWaitS }
    $imagineJob = Get-JsonOrNull ("/api/jobs?kind=imagine&moment=" + [uri]::EscapeDataString($world.Moment))
    if ($imagineJob) {
      $imagineClock = [Diagnostics.Stopwatch]::StartNew()
      $lastSaid = $null
      while ($true) {
        $imagineJob = Get-JsonOrNull ("/api/jobs/" + $imagineJob.id)
        if (-not $imagineJob) { Fail 'GET /api/jobs/<imagine job> did not answer' }
        if ($imagineJob.message -ne $lastSaid) {
          $lastSaid = $imagineJob.message
          Write-Host ('{0,6:N0} s  imagine {1}  {2}' -f $imagineClock.Elapsed.TotalSeconds, $imagineJob.status, $imagineJob.message)
        }
        if ($imagineJob.status -eq 'complete' -or $imagineJob.status -eq 'failed') { break }
        if ($imagineClock.Elapsed.TotalSeconds -ge $imagineWaitS) { break }
        if ($app.HasExited) { Fail "DayCube exited (code $($app.ExitCode)) while the painting ran" }
        Start-Sleep -Seconds $splatPollS
      }
      $imagine['status'] = [string]$imagineJob.status
      $imagine['waited_s'] = Get-Seconds $imagineClock
      $imagine['preempted'] = $imagineJob.preempted
      if ($imagineJob.status -eq 'complete' -and $imagineJob.result) {
        foreach ($name in @('seconds', 'sampler', 'steps', 'painted_share', 'peak_gb')) { $imagine[$name] = $imagineJob.result.$name }
      } elseif ($imagineJob.status -eq 'failed') {
        $imagine['message'] = [string]$imagineJob.message
      } else {
        $imagine['message'] = "still running after $imagineWaitS s: " + [string]$imagineJob.message
      }
    }
  }
  $result['imagine'] = $imagine
  Save-Result
  $imagineLine = 'imagine: status {0}, {1} s, sampler {2}, {3} steps, {4} painted, peak {5} GB' -f $imagine['status'],
    $(if ($null -eq $imagine['seconds']) { 'n/a' } else { $imagine['seconds'] }), $(if ($imagine['sampler']) { $imagine['sampler'] } else { 'n/a' }),
    $(if ($null -eq $imagine['steps']) { 'n/a' } else { $imagine['steps'] }),
    $(if ($null -eq $imagine['painted_share']) { 'n/a' } else { '{0:P0}' -f [double]$imagine['painted_share'] }),
    $(if ($null -eq $imagine['peak_gb']) { 'n/a' } else { $imagine['peak_gb'] })
  if ($imagine['message']) { $imagineLine += ': ' + $imagine['message'] }
  Write-Host $imagineLine
  if ($imagine['status'] -eq 'failed') { Fail "the painting failed: $($imagine['message'])" }

  # 6b. The trained splat. On a GPU, where Brush is installed, the scan queued a training job (kind splat) that runs after the
  # track and the painting; it is followed to its end, up to $splatWaitS s. Not a failure: no job (no GPU, as on CI, or no
  # trainer), and a job still running at the limit (said in the result). A job that fails is.
  $splat = [ordered]@{ queued = $false; status = 'none'; seconds = $null; psnr_db = $null; splats = $null; steps = $null; device = $null
    masked = $null; masked_share = $null; waited_s = 0; wait_limit_s = $splatWaitS; reason = $null }
  $splatJob = Get-JsonOrNull ("/api/jobs?kind=splat&moment=" + [uri]::EscapeDataString($world.Moment))
  if (-not $splatJob) {
    foreach ($logName in @('desktop-api.log', 'desktop.log')) {
      $logFile = Join-Path $vault "logs\$logName"
      if (Test-Path -LiteralPath $logFile) {
        $said = @(Get-Content -LiteralPath $logFile -Encoding UTF8 -ErrorAction SilentlyContinue | Where-Object { $_ -match 'is not trained:' } | Select-Object -Last 1)
        if ($said.Count -gt 0) { $splat['reason'] = Limit-Text $said[0] 300; break }
      }
    }
  } else {
    $splat['queued'] = $true
    $splatClock = [Diagnostics.Stopwatch]::StartNew()
    $lastSaid = $null
    while ($true) {
      $splatJob = Get-JsonOrNull ("/api/jobs/" + $splatJob.id)
      if (-not $splatJob) { Fail 'GET /api/jobs/<splat job> did not answer' }
      if ($splatJob.message -ne $lastSaid) {
        $lastSaid = $splatJob.message
        Write-Host ('{0,6:N0} s  splat {1}  {2}' -f $splatClock.Elapsed.TotalSeconds, $splatJob.status, $splatJob.message)
      }
      if ($splatJob.status -eq 'complete' -or $splatJob.status -eq 'failed') { break }
      if ($splatClock.Elapsed.TotalSeconds -ge $splatWaitS) { break }
      if ($app.HasExited) { Fail "DayCube exited (code $($app.ExitCode)) while the splat was trained" }
      Start-Sleep -Seconds $splatPollS
    }
    $splat['status'] = [string]$splatJob.status
    $splat['waited_s'] = Get-Seconds $splatClock
    $splat['preempted'] = $splatJob.preempted
    if ($splatJob.status -eq 'complete' -and $splatJob.result) {
      $splat['seconds'] = $splatJob.result.seconds
      $splat['psnr_db'] = $splatJob.result.psnr_db
      $splat['splats'] = $splatJob.result.splats
      $splat['steps'] = $splatJob.result.steps
      $splat['device'] = $splatJob.result.device
      $trainedFile = Join-Path $world.Folder 'splat\scene.splat'
      if (Test-Path -LiteralPath $trainedFile) { $splat['trained_bytes'] = (Get-Item -LiteralPath $trainedFile).Length }
      # Whether the movers were masked out of the training, and the share of the pictures' pixels that were (scene.json's
      # splat.training: masked, masked_share; docs/splat.md). Null where scene.json cannot be read or says neither.
      try {
        $trainedScene = Get-Content -LiteralPath (Join-Path $world.Folder 'scene.json') -Raw | ConvertFrom-Json
        if ($trainedScene.splat.training) {
          $splat['masked'] = $trainedScene.splat.training.masked
          $splat['masked_share'] = $trainedScene.splat.training.masked_share
          $splat['imagined_views'] = $trainedScene.splat.training.imagined_views   # the painted views it trained on
        }
        $splat['imagined'] = $trainedScene.splat.imagined   # the splats no real frame saw (docs/splat.md), null without
      } catch { }
    } elseif ($splatJob.status -eq 'failed') {
      $splat['message'] = [string]$splatJob.message
    } else {
      $splat['message'] = "still running after $splatWaitS s: " + [string]$splatJob.message
    }
  }
  $result['splat'] = $splat
  Save-Result
  $splatLine = 'splat: queued {0}, status {1}, {2} s of training, PSNR {3} dB on held-out frames, {4} splats' -f `
    $splat['queued'], $splat['status'], $(if ($null -eq $splat['seconds']) { 'n/a' } else { $splat['seconds'] }),
    $(if ($null -eq $splat['psnr_db']) { 'n/a' } else { Format-Ms $splat['psnr_db'] }), $(if ($null -eq $splat['splats']) { 'n/a' } else { $splat['splats'] })
  if ($splat['message']) { $splatLine += ': ' + $splat['message'] }
  if ($splat['reason']) { $splatLine += ' (' + $splat['reason'] + ')' }
  Write-Host $splatLine
  if ($splat['status'] -eq 'failed') { Fail "the splat training failed: $($splat['message'])" }

  # 7. What the window shows: it moves to the new moment by itself.
  Start-Sleep -Seconds 15
  if ($app.HasExited) { Fail "DayCube exited (code $($app.ExitCode)) before the screen was taken" }
  if ($NoDrag) {   # the whole screen would be the person's own, not the window's
    $result['screenshot'] = 'skipped: -NoDrag'
    Write-Host "screenshot: $($result['screenshot'])"
  } else {
    $bounds = [System.Windows.Forms.Screen]::PrimaryScreen.Bounds
    $bitmap = New-Object System.Drawing.Bitmap $bounds.Width, $bounds.Height
    $graphics = [System.Drawing.Graphics]::FromImage($bitmap)
    $graphics.CopyFromScreen($bounds.Location, [System.Drawing.Point]::Empty, $bounds.Size)
    $bitmap.Save((Join-Path $Out 'world.png'), [System.Drawing.Imaging.ImageFormat]::Png)
    $graphics.Dispose()
    $bitmap.Dispose()
  }

  # 8. The end: a normal close first, then force. Nothing from the install or the packs may be left.
  $clock = [Diagnostics.Stopwatch]::StartNew()
  Stop-Tree $app.Id $false
  $closed = $app.WaitForExit(60000)
  $result['end'] = [ordered]@{ closed_normally = $closed; close_s = Get-Seconds $clock; forced = $false }
  if (-not $closed) {
    Write-Host 'DayCube did not exit within 60 s of a normal close: ending it'
    Stop-Tree $app.Id $true
    $result['end']['forced'] = $true
    if (-not $app.WaitForExit(30000)) { Fail 'DayCube did not exit after being ended' }
  }
  Save-Evidence
  $leftover = @(Get-Leftover)
  for ($i = 0; $leftover.Count -gt 0 -and $i -lt 15; $i++) {
    Start-Sleep -Seconds 2
    $leftover = @(Get-Leftover)
  }
  $result['end']['left_running'] = @($leftover | ForEach-Object { "$($_.ProcessId) $($_.ExecutablePath)" })
  if ($leftover.Count -gt 0) {
    $leftover | Select-Object ProcessId, ExecutablePath, CommandLine | Format-List | Out-String | Write-Host
    Fail 'processes from the install or the packs outlived the app'
  }
} catch {
  Fail "unexpected error at line $($_.InvocationInfo.ScriptLineNumber): $($_.Exception.Message)"
}

Save-Result
$lines = @(
  'Video test passed.',
  $(if ($packWaits) {
      ("pack: the video waited for it, then it was installed: {0:N0} s from the request to the job's release (pack_install_s {1}), {2} MB of environment, {3} MB of models" -f `
          $result['pack'].install_s, $result['pack'].pack_install_s, $result['pack'].pack_mb, $result['pack'].models_mb)
    } else { 'pack: already installed' }),
  ("app: ready in {0:N0} s on port {1}" -f $result['app'].ready_s, $result['app'].port),
  $gpuLine,
  "drop: $($result['os_drop'])",
  $latencyLine,
  $imagineLine,
  $splatLine,
  ("world: {0:N0} s from the start of the scan, {1:N0} triangles, {2} fused frames, {3} keyframes, closed normally: {4}" -f `
      $result['world'].seconds, $result['world'].triangles, $result['world'].fused_frames, $result['world'].keyframes, $result['end'].closed_normally)
)
$lines | ForEach-Object { Write-Host $_ }
if ($env:GITHUB_STEP_SUMMARY) {
  Add-Content -LiteralPath $env:GITHUB_STEP_SUMMARY -Value (@('### Dropped video, installed app') + ($lines | ForEach-Object { "- $_" }))
}
# A drag thread stuck inside DoDragDrop is a background thread (and so is its mouse thread, which stops by itself
# after the drag's time plus 15 s): neither keeps this process alive, and neither touches the app, which is ended by
# taskkill above. exit ends the host process whatever threads are left.
exit 0   # the step's exit code is the last native command's, which taskkill need not have set to 0
