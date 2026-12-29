@echo off
chcp 65001 >nul
cd /d "%~dp0"
if not exist python\python.exe (
  echo 请先把压缩包完整解压，再运行解压出来的文件夹里的这个文件。
  echo Unzip the whole package first, then run this file in the unzipped folder.
  pause
  exit /b 1
)
python\python.exe -W ignore run.py install %*
pause
