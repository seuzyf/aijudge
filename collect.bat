@echo off
setlocal enabledelayedexpansion
chcp 936 >nul 2>&1
title AOI 复判 现场信息采集

rem ==================================================================
rem  AOI 复判"过几分钟才触发" 一键采集脚本
rem  适用: Windows 7 及以上, 无需 Python, 只读不写(只在脚本目录生成报告)
rem
rem  用法:
rem    1. 把本脚本放到复判软件 exe 所在的同一个目录
rem    2. 双击运行, 全程约 5 分钟, 中途别关窗口
rem    3. 跑完把 report.txt 和 check_tail.txt 两个文件发回
rem
rem  注意: 运行时请保持复判软件处于【运行中】状态, 并且最好正在复现问题
rem ==================================================================

rem ==================== 现场参数(只需要改这里) ====================
set "DRIVE=V:"
set "UNC=\\172.16.145.219\InspectResult-AI"
set "AOIIP=172.16.145.219"
set "APPDIR=%~dp0"
set "LAT_ROUNDS=10"
set "WATCH_SEC=180"
rem =============================================================

set "REPORT=%~dp0report.txt"
set "TAIL=%~dp0check_tail.txt"
set "TMPDIRS=%TEMP%\aoi_dirs.txt"

if not exist "%APPDIR%check.log" goto :ask_dir

:start
set "IMG=%DRIVE%\Image"
set "CSV=%DRIVE%\TempInspResult\NGBufferDataList.csv"

> "%REPORT%" echo ================================================================
>>"%REPORT%" echo  AOI 复判 现场信息采集报告
>>"%REPORT%" echo  生成时间: %date% %time%
>>"%REPORT%" echo ================================================================

rem ---------------------------------------------------------------
rem [1] 基本信息
rem ---------------------------------------------------------------
>>"%REPORT%" echo.
>>"%REPORT%" echo [1] 基本信息
>>"%REPORT%" echo ----------------------------------------------------------------
echo. >> "%REPORT%"
ver >> "%REPORT%" 2>&1
>>"%REPORT%" echo 计算机名: %COMPUTERNAME%
>>"%REPORT%" echo 当前用户: %USERNAME%
>>"%REPORT%" echo 程序目录: %APPDIR%
>>"%REPORT%" echo 脚本目录: %~dp0
>>"%REPORT%" echo 系统盘剩余: 
dir %SystemDrive%\ 2>nul | find "可用字节" >> "%REPORT%"
>>"%REPORT%" echo 映射盘: %DRIVE%
>>"%REPORT%" echo UNC   : %UNC%

rem ---------------------------------------------------------------
rem [2] 映射关系与网络
rem ---------------------------------------------------------------
>>"%REPORT%" echo.
>>"%REPORT%" echo [2] 映射关系 (net use)
>>"%REPORT%" echo ----------------------------------------------------------------
net use >> "%REPORT%" 2>&1

>>"%REPORT%" echo.
>>"%REPORT%" echo [2.1] ping %AOIIP%
>>"%REPORT%" echo ----------------------------------------------------------------
ping -n 5 %AOIIP% >> "%REPORT%" 2>&1

>>"%REPORT%" echo.
>>"%REPORT%" echo [2.2] 盘符是否可访问
>>"%REPORT%" echo ----------------------------------------------------------------
if exist "%DRIVE%\" (>>"%REPORT%" echo   %DRIVE%\  可访问) else (>>"%REPORT%" echo   [!!] %DRIVE%\  不可访问)
if exist "%UNC%\"  (>>"%REPORT%" echo   %UNC%  可访问) else (>>"%REPORT%" echo   [!!] %UNC%  不可访问)

rem ---------------------------------------------------------------
rem [3] 共享访问延迟: 映射盘 vs UNC
rem ---------------------------------------------------------------
>>"%REPORT%" echo.
>>"%REPORT%" echo [3] 共享访问延迟 (同一文件, 映射盘 vs UNC, 各 %LAT_ROUNDS% 次)
>>"%REPORT%" echo ----------------------------------------------------------------
set /a FD=0
set /a FU=0
set /a SD=0
set /a SU=0
for /l %%i in (1,1,%LAT_ROUNDS%) do (
    call :now_ms
    set /a "A0=!NOW_MS!"
    type "%CSV%" >nul 2>&1
    set "RD=!errorlevel!"
    call :now_ms
    set /a "D=!NOW_MS!-!A0!"

    call :now_ms
    set /a "B0=!NOW_MS!"
    type "%UNC%\TempInspResult\NGBufferDataList.csv" >nul 2>&1
    set "RU=!errorlevel!"
    call :now_ms
    set /a "U=!NOW_MS!-!B0!"

    if not "!RD!"=="0" set /a FD+=1
    if not "!RU!"=="0" set /a FU+=1
    if !D! gtr 500 set /a SD+=1
    if !U! gtr 500 set /a SU+=1
    >>"%REPORT%" echo   第 %%i 轮:  %DRIVE%=!D!ms [rc=!RD!]    UNC=!U!ms [rc=!RU!]
    ping -n 2 127.0.0.1 >nul
)
>>"%REPORT%" echo   汇总: %DRIVE% 失败 !FD! 次 / 慢(^>500ms) !SD! 次 ; UNC 失败 !FU! 次 / 慢(^>500ms) !SU! 次

rem ---------------------------------------------------------------
rem [4] Image 目录规模  <<< 决定扫描耗时的关键数字
rem ---------------------------------------------------------------
>>"%REPORT%" echo.
>>"%REPORT%" echo [4] Image 目录规模 (主循环每轮要全量扫 3 遍)
>>"%REPORT%" echo ----------------------------------------------------------------
>>"%REPORT%" echo   路径: %IMG%
if not exist "%IMG%\" (
    >>"%REPORT%" echo   [!!] 该路径不可访问, 跳过
    goto :sec5
)
set /a L1=0
for /f %%n in ('dir /ad /b "%IMG%" 2^>nul ^| find /c /v ""') do set L1=%%n
>>"%REPORT%" echo   第一层(组/机种)目录数: %L1%

set /a "T0=0"
call :now_ms
set /a "T0=!NOW_MS!"
dir /ad /b /s /o-d "%IMG%" > "%TMPDIRS%" 2>nul
call :now_ms
set /a "DT=!NOW_MS!-!T0!"

set NDIR=0
for /f %%n in ('type "%TMPDIRS%" ^| find /c /v ""') do set NDIR=%%n
>>"%REPORT%" echo   递归目录总数: %NDIR% 个
>>"%REPORT%" echo   枚举耗时: %DT% ms  (^<-- 这个数字就是每扫描一遍的基线成本)
if not "%NDIR%"=="0" (
    set /a "AVG=DT/NDIR"
    >>"%REPORT%" echo   平均每个目录: !AVG! ms
    set /a "EST=AVG*NDIR*3/1000"
    >>"%REPORT%" echo   估算: 每轮做 3 次全量扫描 = !EST! 秒/轮 ^(不含搬运^)
)
>>"%REPORT%" echo.
>>"%REPORT%" echo   最近 8 个目录(看板子实际在第几层, 应形如 Image\组\产品\批次\14位时间戳):
set /a CNT=0
for /f "usebackq delims=" %%L in ("%TMPDIRS%") do (
    set /a CNT+=1
    >>"%REPORT%" echo     %%L
    if !CNT! geq 8 goto :dirs_done
)
:dirs_done
del "%TMPDIRS%" >nul 2>&1

:sec5
rem ---------------------------------------------------------------
rem [5] NGBufferDataList.csv 实况
rem ---------------------------------------------------------------
>>"%REPORT%" echo.
>>"%REPORT%" echo [5] 触发源 NGBufferDataList.csv
>>"%REPORT%" echo ----------------------------------------------------------------
>>"%REPORT%" echo   路径: %CSV%
if not exist "%CSV%" (
    >>"%REPORT%" echo   [!!] 文件不存在 ^<== 软件永远读不到任何记录
    goto :sec6
)
for %%A in ("%CSV%") do (
    >>"%REPORT%" echo   大小: %%~zA 字节
    >>"%REPORT%" echo   最后修改: %%~tA
)
set NLINE=0
for /f %%n in ('type "%CSV%" ^| find /c /v ""') do set NLINE=%%n
>>"%REPORT%" echo   行数: %NLINE%
>>"%REPORT%" echo   全部内容:
>>"%REPORT%" echo   ------------------------------
type "%CSV%" >> "%REPORT%" 2>&1
>>"%REPORT%" echo   ------------------------------

>>"%REPORT%" echo.
>>"%REPORT%" echo   观察 %WATCH_SEC% 秒, 看设备多久写一次(每 5 秒采样一次):
set /a "ITER=%WATCH_SEC%/5"
set "PST="
set /a CHG=0
for /l %%i in (1,1,%ITER%) do (
    set "CUR="
    for /f %%n in ('type "%CSV%" 2^>nul ^| find /c /v ""') do set "CUR=%%n"
    set "CMT=-"
    for %%A in ("%CSV%") do set "CMT=%%~tA"
    if not "!CUR!!CMT!"=="!PST!" (
        set /a CHG+=1
        >>"%REPORT%" echo     [%time%] 行数=!CUR! 修改时间=!CMT!
    )
    set "PST=!CUR!!CMT!"
    ping -n 6 127.0.0.1 >nul
)
>>"%REPORT%" echo   观察期内变化 !CHG! 次 (0 次 = 设备压根没写)

:sec6
rem ---------------------------------------------------------------
rem [6] config.txt 全文
rem ---------------------------------------------------------------
>>"%REPORT%" echo.
>>"%REPORT%" echo [6] config.txt (软件目录)
>>"%REPORT%" echo ----------------------------------------------------------------
if exist "%APPDIR%config.txt" (
    type "%APPDIR%config.txt" >> "%REPORT%" 2>&1
) else (
    >>"%REPORT%" echo   [!!] 没找到 %APPDIR%config.txt
)

rem ---------------------------------------------------------------
rem [7] 进程状态
rem ---------------------------------------------------------------
>>"%REPORT%" echo.
>>"%REPORT%" echo [7] 复判进程状态 (正常应为 2 个: 界面 + 复判子进程)
>>"%REPORT%" echo ----------------------------------------------------------------
set PC=0
for /f %%n in ('tasklist ^| find /c /i "AOI"') do set PC=%%n
>>"%REPORT%" echo   进程数: %PC%
tasklist | findstr /i "AOI" >> "%REPORT%" 2>&1
>>"%REPORT%" echo.
>>"%REPORT%" echo   CPU 时间(用户态/内核态, 采样两次看是否在干活):
wmic process get Name,ProcessId,WorkingSetSize,UserModeTime,KernelModeTime 2>nul | findstr /i "AOI" >> "%REPORT%" 2>&1

rem ---------------------------------------------------------------
rem [8] check.log 统计 + 尾部
rem ---------------------------------------------------------------
>>"%REPORT%" echo.
>>"%REPORT%" echo [8] check.log 统计
>>"%REPORT%" echo ----------------------------------------------------------------
if not exist "%APPDIR%check.log" (
    >>"%REPORT%" echo   [!!] 没找到 %APPDIR%check.log
    goto :sec9
)
for %%A in ("%APPDIR%check.log") do (
    >>"%REPORT%" echo   大小: %%~zA 字节
    >>"%REPORT%" echo   最后修改: %%~tA
)
set TL=0
for /f %%n in ('find /c /v "" ^< "%APPDIR%check.log"') do set TL=%%n
>>"%REPORT%" echo   总行数: %TL%

set /a "SKIP=TL-1500"
if %SKIP% lss 0 set "SKIP=0"
more +%SKIP% "%APPDIR%check.log" > "%TAIL%" 2>nul
>>"%REPORT%" echo   最后 1500 行已单独保存: %TAIL%

>>"%REPORT%" echo.
>>"%REPORT%" echo   关键日志出现次数:
call :count "监控源为空"
call :count "心跳"
call :count "找不到 Image 文件夹"
call :count "NG.xml 超时未生成"
call :count "残留扫描"
call :count "孤儿板"
call :count "过滤"
call :count "WinError"
call :count "IO稳定"
call :count "完整性检查"
call :count "监控主循环出现异常"

>>"%REPORT%" echo.
>>"%REPORT%" echo   最近 20 条 [心跳] (若已部署新版才有):
>>"%REPORT%" echo   ------------------------------
set /a HS=0
for /f %%n in ('findstr /c:"[心跳]" "%APPDIR%check.log" ^| find /c /v ""') do set HS=%%n
set /a "HSKIP=HS-20"
if %HSKIP% lss 0 set "HSKIP=0"
if not "%HS%"=="0" findstr /c:"[心跳]" "%APPDIR%check.log" | more +%HSKIP% >> "%REPORT%" 2>nul
if "%HS%"=="0" >>"%REPORT%" echo   (无, 说明现场还是旧版)
>>"%REPORT%" echo   ------------------------------

rem ---------------------------------------------------------------
rem [9] 相关注册表
rem ---------------------------------------------------------------
:sec9
>>"%REPORT%" echo.
>>"%REPORT%" echo [9] SMB 客户端参数
>>"%REPORT%" echo ----------------------------------------------------------------
reg query "HKLM\SYSTEM\CurrentControlSet\Services\LanmanWorkstation\Parameters" >> "%REPORT%" 2>&1
>>"%REPORT%" echo.
>>"%REPORT%" echo [9.1] 网卡(看是否有节电设置)
wmic nic where "NetEnabled=true" get Name,Speed >> "%REPORT%" 2>&1

rem ---------------------------------------------------------------
rem 结束
rem ---------------------------------------------------------------
>>"%REPORT%" echo.
>>"%REPORT%" echo ================================================================
>>"%REPORT%" echo  采集完成: %date% %time%
>>"%REPORT%" echo ================================================================

echo.
echo ============================================================
echo   采集完成
echo   报告  : %REPORT%
echo   日志尾: %TAIL%
echo.
echo   请把这两个文件发回 (report.txt / check_tail.txt)
echo ============================================================
echo.
pause
goto :eof


rem ==================================================================
:ask_dir
echo.
echo   没有在 %APPDIR% 找到 check.log
echo   请把本脚本放到复判软件 exe 的同一个目录再运行,
echo   或者现在直接输入软件所在目录(结尾带反斜杠), 例如 D:\AOI\
echo.
set /p APPDIR=  目录: 
if not exist "%APPDIR%check.log" (
    echo   仍然找不到 check.log, 退出.
    pause
    goto :eof
)
goto :start

rem ==================================================================
:count
set /a "C=0"
for /f %%n in ('findstr /c:%1 "%APPDIR%check.log" ^| find /c /v ""') do set C=%%n
>>"%REPORT%" echo     %~1 : %C% 次
goto :eof

rem ==================================================================
:now_ms
setlocal
set "T=%time: =0%"
for /f "tokens=1-4 delims=:.," %%a in ("%T%") do (
    set /a "M=(((1%%a-100)*60+(1%%b-100))*60+(1%%c-100))*100+(1%%d-100)"
)
endlocal & set "NOW_MS=%M%"
goto :eof
