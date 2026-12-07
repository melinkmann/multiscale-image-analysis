# Building MIA with Visual Studio (first time)

For Windows with Visual Studio 2026 (version 18). No Visual Studio experience needed. Plan for
about an hour, mostly waiting for downloads, and about 5 GB of disk space.

What you end up with: `build\multiscale-image-analysis.exe`, built from the branch that is checked
out (`multisample/phase5` contains all multi-sample work).

## 1. Check that Visual Studio can build C++

1. Press the Windows key, type **Visual Studio Installer** and open it.
2. Next to Visual Studio Community 2026, click **Modify**.
3. On the **Workloads** tab, **Desktop development with C++** must be ticked. If it isn't, tick it
   and click **Modify** (bottom right). Then close the installer.

## 2. Get the libraries (one script)

MIA needs a few libraries that are not part of the repository: Qt (the user interface), pybind11,
spdlog and json.hpp (small C++ libraries), and the Python that MIA ships with. You don't install
Python yourself: the script copies two folders from the Python 3.13 you already have, and
downloads the separate copy of Python that MIA runs with.

Open PowerShell (Windows key, type **PowerShell**), then:

```powershell
cd C:\Users\elinkman\PyCharmMiscProject\mammaMIA\multiscale-image-analysis
```

```powershell
powershell -ExecutionPolicy Bypass -File scripts\setup-build.ps1
```

It prints one block per step and ends with "All set". Qt is the big download (about 1 GB) and
goes to `C:\Qt\6.9.1\msvc2022_64`. If a step fails (for example the internet connection drops),
just run the same command again: finished steps are skipped.

## 3. Install the Qt extension for Visual Studio

1. Open **Visual Studio 2026**. If it shows a start window, click **Continue without code**.
2. Menu **Extensions > Manage Extensions**.
3. Choose **Browse**, search for **Qt Visual Studio Tools**, click **Install**.
4. Close Visual Studio completely. The extension installs while it is closed (a small installer
   window appears; click **Modify** if it asks). Then open Visual Studio again.

## 4. Tell the extension where Qt is

1. Menu **Extensions > Qt VS Tools > Qt Versions**. A settings window opens.
2. Add a version (the **+** button or the row **<add new Qt version>**):
   - Name: `6.9.1_msvc2022_64`
   - Location / path: `C:\Qt\6.9.1\msvc2022_64\bin\qmake.exe` (if it asks for a folder:
     `C:\Qt\6.9.1\msvc2022_64`)
3. Make it the **default** version (tick or button "Default"), then **OK**.

## 5. Open the project

1. Menu **File > Open > Project/Solution...** and choose
   `multiscale-image-analysis.sln` in the repository folder.
   (Not "Open Folder": that mode doesn't use the project settings. If a `CppProperties.json`
   file appeared from trying that, it can be deleted.)
2. In the toolbar at the top, set the two drop-downs to **Release** and **x64**.
3. If Visual Studio offers to upgrade or retarget the project, accept.

## 6. Build

Menu **Build > Build Solution** (or Ctrl+Shift+B). The **Output** window at the bottom shows the
progress; the first build takes a few minutes. It ends with a line like
`========== Build: 1 succeeded, 0 failed ==========`.

The multi-sample code has never been compiled before, so the first build will probably fail with
some errors. That's expected. To send them to Claude:

1. Click into the Output window (menu **View > Output** if it's hidden; "Show output from:
   **Build**").
2. Ctrl+A, Ctrl+C, and paste the text into the chat.

## 7. Run

Menu **Debug > Start Without Debugging** (Ctrl+F5).

The setup script has already installed MIA's Python packages, and each build copies Qt's files
next to the program, so `build\multiscale-image-analysis.exe` can also be started by
double-clicking it.

If MIA nevertheless says on its first start that it needs to install Python packages (for example
because `build\python` was deleted), click OK, wait a few minutes, and start it again when it asks.

## Troubleshooting

| Message | What to do |
|---|---|
| `QtMsBuild: could not locate qt.targets` | Step 3 is missing, or Visual Studio was not restarted after it. |
| `There's no Qt version assigned` / `no default Qt version` | Step 4: add Qt 6.9.1 and make it the default. |
| `MSB8020: The build tools for v145 cannot be found` | Step 1: the C++ workload is missing. |
| `Cannot open include file: 'pybind11/embed.h'` (or `json.hpp`, `spdlog`, `Python.h`) | Run the script in step 2 again and check that it ends with "All set". |
| `Qt6Core.dll was not found`, or "Einsprungpunkt nicht gefunden" / "entry point not found" for a Qt function | Build again: each build copies Qt 6.9.1's files next to the .exe. Without them, Windows may pick up another program's older Qt from the PATH (MiKTeX ships one). |
| PowerShell says running scripts is disabled | Use the exact command in step 2; `-ExecutionPolicy Bypass` allows only this one run. |

## Switching branches

Visual Studio builds whatever branch is checked out. The current branch is shown at the bottom
right of Visual Studio; click it to switch (for example back to `master` for the original MIA).
Build again after switching.
