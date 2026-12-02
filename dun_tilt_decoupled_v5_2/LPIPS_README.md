# DUN-Tilt LPIPS
入口保持为 dun_tilt/dun_tilt_test_partial.py，设置原checkpoint/test_list/output_dir路径即可。
安装：运行测试的Python环境执行 python -m pip install lpips==0.1.4。
默认 --lpips_space gray：RGB按0.299R+0.587G+0.114B转换灰度再复制三通道；--lpips_space rgb 使用彩色图。
--lpips_net alex 默认官方LPIPS v0.1 AlexNet，参数冻结，越小越好，需要清晰GT。图像[0,1]截断后映射到[-1,1]。metric_border同原指标，裁边后至少32×32。
--lpips_batch_size 1控制LPIPS每次前向帧数；与模型batch_size独立。
--lpips_backbone_weights 可传本地torchvision完整AlexNet/VGG16权重；--lpips_linear_weights可传对应官方v0.1校准权重，默认使用安装包自带权重。首次骨干读取缓存或联网下载，不使用随机骨干替代。
--skip_lpips明确关闭，CSV留空、JSON为null，不以0代替缺失。
--log_every 默认1，单位是数据批次；可改20，最后一批也打印。
metrics.csv新增input_lpips/output_lpips；summary.json新增均值、改善量和协议。沿用原全片段逐帧算术平均，不新增valid过滤。
原RGB PSNR/SSIM、EPE、光流强度分桶、EMA权重选择、样本/中心裁剪和模型推理保持原样。分桶指标仍是原PSNR/SSIM/EPE，本次LPIPS为逐帧及全局指标。
验证使用CPU、小型随机DUN模型和合成序列、官方预训练AlexNet，未在用户GPU或实际训练权重上测试。
