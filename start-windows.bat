@echo off
setlocal
cd /d "%~dp0"
title AI Image Local - motor

where python >nul 2>nul
if errorlevel 1 (
  echo.
  echo  No se encuentra Python. Instala Python 3.10 - 3.12 desde https://www.python.org
  echo  y marca "Add python.exe to PATH" durante la instalacion.
  pause
  exit /b 1
)

if not exist ".venv\Scripts\python.exe" (
  echo  Creando entorno virtual...
  python -m venv .venv || goto :fail
)
call ".venv\Scripts\activate.bat"

if not exist ".venv\.instalado" (
  echo.
  echo  Instalando dependencias ^(solo la primera vez, unos minutos^)...
  python -m pip install --upgrade pip || goto :fail
  pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128 || goto :fail
  pip install -r server\requirements.txt || goto :fail
  echo ok> ".venv\.instalado"
)

if "%AI_IMAGE_OFFLOAD%"=="" set AI_IMAGE_OFFLOAD=model
if "%AI_IMAGE_PORT%"=="" set AI_IMAGE_PORT=7860

rem Abre la web local cuando el motor haya arrancado
start "" /b cmd /c "timeout /t 8 >nul & start http://127.0.0.1:%AI_IMAGE_PORT%/"

python server\server.py
echo.
echo  El motor se ha detenido.
pause
exit /b 0

:fail
echo.
echo  Algo fallo durante la instalacion. Revisa el mensaje de arriba.
echo  Para reinstalar desde cero, borra la carpeta .venv y vuelve a ejecutar este archivo.
pause
exit /b 1
