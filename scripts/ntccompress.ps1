# 批量进行ntc压缩

# 定义任务列表：JSON文件名 -> 输出NTC文件名
$tasks = @(
    @("manifest_06ja.json", "Building_06ja.ntc"),
    @("manifest_06jb.json", "Building_06jb.ntc"),
    @("manifest_06jc.json", "Building_06jc.ntc"),
    @("manifest_06m.json",  "Building_06m.ntc"),
    @("manifest_wall.json", "Wall_005.ntc")
)

# ntc-cli 路径
$exePath = "..\..\..\bin\windows-x64\ntc-cli.exe"

foreach ($task in $tasks) {
    $json = $task[0]
    $output = $task[1]
    Write-Host "正在处理: $json -> $output ..."
    
    # 执行命令
    & $exePath --loadManifest=$json --saveCompressed=$output --bitsPerPixel=8 --compress
}

Write-Host "所有任务处理完成！"