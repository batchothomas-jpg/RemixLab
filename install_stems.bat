@echo off
REM ===================================================================
REM  RemixLab - separation de stems (Demucs) + acceleration Radeon
REM ===================================================================
setlocal
cd /d "%~dp0"

if not exist ".venv" (
    echo [ERREUR] Lance d'abord install.bat.
    pause
    exit /b 1
)
call .venv\Scripts\activate.bat

echo.
echo  Demucs a besoin de PyTorch (~2,5 Go de telechargement).
echo.
echo  Quelle version de PyTorch installer ?
echo.
echo    [1] CPU              marche partout, environ 1 min de calcul par
echo                         minute d'audio. Le choix sur si tu hesites.
echo.
echo    [2] CPU + DirectML   utilise ta Radeon via Direct3D 12. Plus rapide
echo                         pour Demucs. RemixLab retombe automatiquement
echo                         sur le CPU si un operateur manque.
echo.
echo    [3] ROCm (officiel AMD, Windows) - uniquement pour les
echo                         RX 9070 / 9070 XT / 9060 XT, RX 7900 XTX,
echo                         Radeon PRO W7900 et Ryzen AI. Sur une autre
echo                         carte, choisis 2.
echo.
set /p CHOIX="Ton choix [1/2/3] : "

if "%CHOIX%"=="2" goto directml
if "%CHOIX%"=="3" goto rocm

:cpu
echo.
echo  Installation de PyTorch CPU ...
pip install torch torchaudio --index-url https://download.pytorch.org/whl/cpu
goto demucs

:directml
echo.
echo  Installation de PyTorch CPU + torch-directml ...
pip install torch torchaudio --index-url https://download.pytorch.org/whl/cpu
pip install torch-directml
goto demucs

:rocm
echo.
echo  Les roues ROCm pour Windows se recuperent chez AMD. Ouvre :
echo    https://rocm.docs.amd.com/projects/radeon-ryzen/en/latest/docs/install/installrad/windows/install-pytorch.html
echo.
echo  Verifie d'abord que ta carte figure dans la liste supportee ; sinon
echo  relance ce script et choisis 2.
echo.
pause
goto demucs

:demucs
echo.
echo  Installation de Demucs ...
pip install demucs
if errorlevel 1 (
    echo [ERREUR] Installation de Demucs echouee.
    pause
    exit /b 1
)

echo.
echo  Verification :
python cli.py hardware

echo.
echo  Termine. Les stems sont disponibles dans l'onglet 5 de l'interface,
echo  ou avec :  python cli.py stems mon_instru.wav
echo.
pause
