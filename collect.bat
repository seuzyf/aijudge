@echo off
setlocal enabledelayedexpansion
chcp 936 >nul 2>&1
title AOI 复判 现场信息采集 v2

rem ==================================================================
rem  AOI 复判"过几分钟才触发" 一键采集脚本  v2
rem  适用: Windows 7 及以上, 无需 Python, 只读不写(只在脚本目录生成报告)
rem
rem  v2 修正:
rem    - 自动从 config.txt 的 ImagePath / ResultPath 推导真实路径
rem      (v1 写死 V:\Image, 是错的, 实际是 V:\InspectResult-AI\Image)
rem    - 自动从 net use 反推 UNC 路径, 不再写死 IP
rem    - 增加 check.log 是否还在增长、进程启动时间、更多关键字统计
rem
rem  用法:
rem    1. 把本脚本放到复判软件 exe 所在的同一个目录
rem    2. 双击运行, 全程约 5 分钟, 中途别关窗口
rem    3. 跑完把 report.txt 和 check_tail.txt 两个文件发回
rem  注意: 运行时请保持复判软件处于【运行中】状态
rem ==================================================================

rem ==================== 现场参数 ====================
set "DRIVE=V:"
set "APPDIR=%~dp0"
set "LAT_ROUNDS=10"
set "WATCH_SEC=180"
rem  UNC 服务器地址(V: 实际映射到的位置), 现场是 172.16.104.69
set "UNC=\\172.16.104.69\Eagle3D_data2"
rem =================================================

set "REPORT=%~dp0report.txt"
set "TAIL=%~dp0check_tail.txt"
set "TMPDIRS=%TEMP%\aoi_dirs.txt"

if not exist "%APPDIR%config.txt" goto :ask_dir

:start
rem ---------------- 1. 从 config.txt 读真实路径 ----------------
set "ROOT="
set "RES="
for /f "usebackq tokens=1,* delims==" %%a in ("%APPDIR%config.txt") do (
    if /i "%%a"=="ImagePath"  set "ROOT=%%b"
    if /i "%%a"=="ResultPath" set "RES=%%b"
)

if not defined ROOT (
    > "%REPORT%" echo ================================================================
    >>"%REPORT%" echo  [XX] config.txt 里读不到 ImagePath, 脚本无法继续
    >>"%REPORT%" echo  请确认 %APPDIR%config.txt 里有 ImagePath= 这一行
    echo.
    echo   [XX] config.txt 里读不到 ImagePath, 已退出. 见 %REPORT%
    pause
    goto :eof
)

rem ---------------- 2. 反推 UNC ----------------
if not defined UNC (
    for /f "skip=1 delims=" %%L in ('wmic logicaldisk where "DeviceID='%DRIVE%'" get ProviderName 2^>nul') do (
        if not defined UNC (
            for /f "tokens=1" %%M in ("%%L") do set "UNC=%%M"
        )
    )
)

set "UNCTEST="
if defined ROOT (
    if /i "!ROOT:~0,2!"=="%DRIVE%" (
        set "REL=!ROOT:%DRIVE%=!"
        if defined UNC set "UNCTEST=!UNC!!REL!"
    ) else (
        set "UNCTEST=!ROOT!"
    )
)

set "IMG=%ROOT%\Image"
set "CSV=%ROOT%\TempInspResult\NGBufferDataList.csv"
set "CSV_U="
if defined UNCTEST set "CSV_U=%UNCTEST%\TempInspResult\NGBufferDataList.csv"

> "%REPORT%" echo ================================================================
>>"%REPORT%" echo  AOI 复判 现场信息采集报告  v2
>>"%REPORT%" echo  生成时间: %date% %time%
>>"%REPORT%" echo ================================================================
>>"%REPORT%" echo.
>>"%REPORT%" echo  【脚本推导出的路径, 请先核对这三行对不对】
>>"%REPORT%" echo    ImagePath  = %ROOT%
>>"%REPORT%" echo    图片根目录 = %IMG%
>>"%REPORT%" echo    NGBuffer   = %CSV%
>>"%REPORT%" echo.    (来自 config.txt: ImagePath / ResultPath)
>>"%REPORT%" echo    ResultPath = %RES%
>>"%REPORT%" echo    %DRIVE% 映射到 = %UNC%
>>"%REPORT%" echo    对应的 UNC = %UNCTEST%

rem ---------------------------------------------------------------
>>"%REPORT%" echo.
>>"%REPORT%" echo [1] 基本信息
>>"%REPORT%" echo ----------------------------------------------------------------
ver >> "%REPORT%" 2>&1
>>"%REPORT%" echo 计算机名: %COMPUTERNAME%
>>"%REPORT%" echo 当前用户: %USERNAME%
>>"%REPORT%" echo 程序目录: %APPDIR%
>>"%REPORT%" echo 系统时间: %date% %time%
>>"%REPORT%" echo.
>>"%REPORT%" echo   内存 (KB) 与页面文件:
wmic OS get TotalVisibleMemorySize,FreePhysicalMemory 2>nul >> "%REPORT%"
wmic pagefile get AllocatedBaseSize,CurrentUsage 2>nul >> "%REPORT%"

rem ---------------------------------------------------------------
>>"%REPORT%" echo.
>>"%REPORT%" echo [2] 映射关系 (net use)
>>"%REPORT%" echo ----------------------------------------------------------------
net use >> "%REPORT%" 2>&1

>>"%REPORT%" echo.
>>"%REPORT%" echo [2.1] 可达性
>>"%REPORT%" echo ----------------------------------------------------------------
if exist "%ROOT%\" (>>"%REPORT%" echo   ImagePath     可访问: %ROOT%) else (>>"%REPORT%" echo   [XX] ImagePath 不可访问: %ROOT%)
if exist "%DRIVE%\" (>>"%REPORT%" echo   %DRIVE%\ 可访问) else (>>"%REPORT%" echo   [XX] %DRIVE%\ 不可访问)
if defined UNCTEST (
    if exist "%UNCTEST%\" (>>"%REPORT%" echo   UNC 可访问: %UNCTEST%) else (>>"%REPORT%" echo   [XX] UNC 不可访问: %UNCTEST%)
)
>>"%REPORT%" echo.
>>"%REPORT%" echo   服务器 ping 测试:
if defined UNC (
    for /f "tokens=1 delims=\" %%s in ("%UNC%") do ping -n 5 %%s >> "%REPORT%" 2>&1
)

rem ---------------------------------------------------------------
>>"%REPORT%" echo.
>>"%REPORT%" echo [3] 共享读延迟 (同一个 CSV, 映射盘 vs UNC, 各 %LAT_ROUNDS% 次)
>>"%REPORT%" echo ----------------------------------------------------------------
if not exist "%CSV%" (
    >>"%REPORT%" echo   [XX] CSV 不存在, 跳过: %CSV%
    goto :sec4
)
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

    set /a "U=-1"
    if defined CSV_U (
        call :now_ms
        set /a "B0=!NOW_MS!"
        type "%CSV_U%" >nul 2>&1
        set "RU=!errorlevel!"
        call :now_ms
        set /a "U=!NOW_MS!-!B0!"
    )

    if not "!RD!"=="0" set /a FD+=1
    if !D! gtr 500 set /a SD+=1
    if !U! geq 0 (
        if !U! gtr 500 set /a SU+=1
        >>"%REPORT%" echo   第 %%i 轮:  %DRIVE%=!D!ms [rc=!RD!]    UNC=!U!ms
    ) else (
        >>"%REPORT%" echo   第 %%i 轮:  %DRIVE%=!D!ms [rc=!RD!]
    )
    ping -n 2 127.0.0.1 >nul
)
>>"%REPORT%" echo   汇总: %DRIVE% 读失败 !FD! 次, 慢(^>500ms) !SD! 次 ; UNC 慢 !SU! 次

:sec4
rem ---------------------------------------------------------------
>>"%REPORT%" echo.
>>"%REPORT%" echo [4] Image 目录规模 (主循环每轮要全量扫 3 遍)
>>"%REPORT%" echo ----------------------------------------------------------------
>>"%REPORT%" echo   路径: %IMG%
if not exist "%IMG%\" (
    >>"%REPORT%" echo   [XX] 不可访问: %IMG%
    >>"%REPORT%" echo   %ROOT% 下的内容:
    dir /ad /b "%ROOT%" >> "%REPORT%" 2>&1
    goto :sec5
)
set /a L1=0
for /f %%n in ('dir /ad /b "%IMG%" 2^>nul ^| find /c /v ""') do set L1=%%n
>>"%REPORT%" echo   第一层(组/机种)目录数: %L1%

call :now_ms
set /a "T0=!NOW_MS!"
dir /ad /b /s /o-d "%IMG%" > "%TMPDIRS%" 2>nul
call :now_ms
set /a "DT=!NOW_MS!-!T0!"

set NDIR=0
for /f %%n in ('type "%TMPDIRS%" ^| find /c /v ""') do set NDIR=%%n
>>"%REPORT%" echo   递归目录总数: %NDIR% 个
>>"%REPORT%" echo   枚举耗时: %DT% ms   ^<-- 每扫描一遍的基线成本
if not "%NDIR%"=="0" (
    set /a "AVG=DT/NDIR"
    >>"%REPORT%" echo   平均每个目录: !AVG! ms
    set /a "EST=AVG*NDIR*3"
    set /a "EST2=EST/1000"
    >>"%REPORT%" echo   估算每轮 3 次全量扫描: !EST2! 秒
)
>>"%REPORT%" echo.
>>"%REPORT%" echo   最近 8 个目录 ^(看板子在第几层, 应为 Image\组\产品\批次\14位时间戳^):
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
>>"%REPORT%" echo.
>>"%REPORT%" echo [5] 触发源 NGBufferDataList.csv
>>"%REPORT%" echo ----------------------------------------------------------------
>>"%REPORT%" echo   路径: %CSV%
if not exist "%CSV%" (
    >>"%REPORT%" echo   [XX] 文件不存在 ^<== 软件永远读不到任何记录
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
>>"%REPORT%" echo   观察 %WATCH_SEC% 秒 ^(每 5 秒采样, 看设备多久写一次^):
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
>>"%REPORT%" echo   观察期内变化 !CHG! 次  ^(0 次 = 设备压根没写^)

:sec6
rem ---------------------------------------------------------------
>>"%REPORT%" echo.
>>"%REPORT%" echo [6] config.txt 全文
>>"%REPORT%" echo ----------------------------------------------------------------
type "%APPDIR%config.txt" >> "%REPORT%" 2>&1

rem ---------------------------------------------------------------
>>"%REPORT%" echo.
>>"%REPORT%" echo [7] 进程状态 (正常应为 2 个: 界面 + 复判子进程)
>>"%REPORT%" echo ----------------------------------------------------------------
set PC=0
for /f %%n in ('tasklist ^| find /c /i "AOI"') do set PC=%%n
>>"%REPORT%" echo   进程数: %PC%
tasklist | findstr /i "AOI" >> "%REPORT%" 2>&1
>>"%REPORT%" echo.
>>"%REPORT%" echo   进程启动时间:
wmic process get Name,ProcessId,CreationDate 2>nul | findstr /i "AOI" >> "%REPORT%" 2>&1
>>"%REPORT%" echo.
>>"%REPORT%" echo   CPU/内存:
wmic process get Name,ProcessId,WorkingSetSize,UserModeTime,KernelModeTime 2>nul | findstr /i "AOI" >> "%REPORT%" 2>&1

rem ---------------------------------------------------------------
>>"%REPORT%" echo.
>>"%REPORT%" echo [8] check.log 统计
>>"%REPORT%" echo ----------------------------------------------------------------
if not exist "%APPDIR%check.log" (
    >>"%REPORT%" echo   [XX] 没找到 %APPDIR%check.log
    goto :sec9
)
for %%A in ("%APPDIR%check.log") do (
    >>"%REPORT%" echo   大小: %%~zA 字节
    >>"%REPORT%" echo   最后修改: %%~tA
)
set TL=0
for /f %%n in ('find /c /v "" ^< "%APPDIR%check.log"') do set TL=%%n
>>"%REPORT%" echo   总行数: %TL%

>>"%REPORT%" echo.
>>"%REPORT%" echo   日志是否还在增长 ^(采样 10 秒^):
for %%A in ("%APPDIR%check.log") do set "L1=%%~zA"
ping -n 11 127.0.0.1 >nul
for %%A in ("%APPDIR%check.log") do set "L2=%%~zA"
set /a LD=L2-L1
>>"%REPORT%" echo     10 秒前 %L1% 字节, 现在 %L2% 字节, 增长 %LD% 字节

set /a "SKIP=TL-1500"
if %SKIP% lss 0 set "SKIP=0"
more +%SKIP% "%APPDIR%check.log" > "%TAIL%" 2>nul
>>"%REPORT%" echo   最后 1500 行已单独保存: %TAIL%

>>"%REPORT%" echo.
>>"%REPORT%" echo   关键日志出现次数:
call :count "监控源为空"
call :count "监控主循环出现异常"
call :count "心跳"
call :count "NG批量"
call :count "开始复判单板"
call :count "复判完成"
call :count "残留扫描"
call :count "孤儿板"
call :count "找不到 Image 文件夹"
call :count "NG.xml 超时未生成"
call :count "WinError"
call :count "IO稳定"
call :count "已开始复判"
call :count "软件启动"

rem ---------------------------------------------------------------
:sec9
>>"%REPORT%" echo.
>>"%REPORT%" echo [9] SMB 客户端参数
>>"%REPORT%" echo ----------------------------------------------------------------
reg query "HKLM\SYSTEM\CurrentControlSet\Services\LanmanWorkstation\Parameters" >> "%REPORT%" 2>&1
>>"%REPORT%" echo.
>>"%REPORT%" echo [9.1] 网卡
wmic nic where "NetEnabled=true" get Name,Speed >> "%REPORT%" 2>&1

>>"%REPORT%" echo.
>>"%REPORT%" echo ================================================================
>>"%REPORT%" echo  采集完成: %date% %time%
>>"%REPORT%" echo ================================================================

echo.
echo ============================================================
echo   采集完成
echo   报告  : %REPORT%
echo   日志尾: %TAIL%
echo   请把这两个文件发回
echo ============================================================
echo.
pause
goto :eof


rem ==================================================================
:ask_dir
echo.
echo   没有在 %APPDIR% 找到 config.txt
echo   请把本脚本放到复判软件 exe 的同一个目录再运行,
echo   或者现在输入软件目录 ^(结尾带反斜杠^), 例如 D:\AI-Repair\
echo.
set /p APPDIR=  目录: 
if not exist "%APPDIR%config.txt" (
    echo   仍然找不到 config.txt, 退出.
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
