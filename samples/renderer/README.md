# NTC Renderer

Please refer to the [Renderer User Guide](/docs/Renderer.md) document.


编译：
`cmake -S c:\Coding\NTC\RTXNTC -B c:\Coding\NTC\RTXNTC\build -DNTC_ENABLE_TENSORRT_SR=ON -DTENSORRT_ROOT=C:\TensorRT-10.13.3.9`

`cmake --build c:\Coding\NTC\RTXNTC\build --target ntc-renderer --clean-first`

指定超分模型：
`set "NTC_SR_ENGINE=C:\\Coding\\Super-Resolution\\SMFANet\\to_tensorrt\\tensorrt_model\\SMFANet_fp32_1x3x1024x1024.engine"`

运行：
`bin\windows-x64\ntc-renderer.exe`