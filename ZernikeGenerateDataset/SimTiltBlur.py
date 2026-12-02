# -*- coding utf-8 -*-
# @Time  :2022/10/12 19:31
# @Author:程久明
# 目标：利用Simulating Anisoplanatic Turbulence by Sampling Inter-modal and Spatially Correlated Zernike Coefficients的方法模拟出倾斜和模糊的结果
import time

from matplotlib import pyplot as plt
import numpy as np
import math
from PIL import Image
from scipy import integrate
import TurbSim_v1_main as util


N = 512 # 图片的尺寸 -- 假设图片为方型 单位(像素)
# 对图像进行截取
# img = Image.open('/home/aiofm/airplane_origin/Origin_plane.JPEG').convert('L')
# img = Image.open('/home/aiofm/10e-16退化图像对比/boathouse_gray.png').convert('L')

# img=Image.open('/media/aiofm/F/20240920OnlyTilt/15e-16/Input_25/Test/Test_Origin_14.JPEG')
img=Image.open('/media/aiofm/F/20240920OnlyTilt/15e-16/Input_25/Test/Test_T_14.JPEG')

img=img.resize((N,N))

# img.save('/home/aiofm/airplane_origin/Origin_plane_gray.JPEG')
# 将I转化为矩阵
img = np.asfarray(img)
img=img/256;

# plt.imshow(img,cmap='gray',vmin=0,vmax=1)
# plt.imshow(img,vmin=0,vmax=1)
# plt.show()

D = 0.2034 # 光学系统的口径 单位(米)
L = 7000 # 传播距离 单位(米)
wvl = 0.525e-6 # 平均波长 单位(米)-- 通常，在光谱中间适当的位置就足够了
obj_size = N*L*wvl/(2*D); # 目标平面的尺寸大小，单位(米)
Cn2=15e-16;  #大气结构参数Cn2 单位(m^(-2/3))

def f1(z):
    return (z/L)**(5/3);
integ,_=integrate.quad(f1, 0, L);

r0 = ((0.423*(2*math.pi/wvl)**2)*Cn2*integ)**(-3/5); # 大气相干长度(也称：Fried参数). D/r0的大小相当重要
print('ro:',r0)

param_obj = util.p_obj(N, D, L, r0, wvl, obj_size) # 生成参数对象时，会在此函数中计算其他一些内容，有关详细信息，请参阅def

print("目标尺寸：",param_obj['N'] * param_obj['delta0'], "最大s:",param_obj['smax'], "缩放比例：",param_obj['scaling'],"D/r0:",param_obj['Dr0']);

S = util.gen_PSD(param_obj) # 生成功率谱密度 PSD
param_obj['S'] = S # 为方便起见，将PSD附加到参数对象

# for i in range(100):
#     #先倾斜再模糊
#
#     img_tilt, _ = util.genTiltImg(img, param_obj) # generating the tilt-only image
#     img_blur = util.genBlurImage(param_obj, img_tilt)
#
#     plt.imshow(img_tilt,cmap='gray',vmin=0,vmax=1)
#     plt.show()
#     plt.imshow(img_blur, cmap='gray', vmin=0, vmax=1)
#     plt.show()

# for i in range(100):
#     s = time.time()
#     img_tilt, _ = util.genTiltImg(img, param_obj)  # generating the tilt-only image
#     e = time.time()
#     t = e - s
#
#     img_tilt1 = (img_tilt * 255).astype(np.uint8)
#     image = Image.fromarray(img_tilt1, 'L')
#     path='/home/aiofm/10e-16_100_boathouse/'
#     image.save(path+str(i)+'.png')

#################################################################################
# img_tilt, _ = util.genTiltImg(img, param_obj)  # generating the tilt-only image
# img_tilt1 = (img_tilt * 255).astype(np.uint8)
# image = Image.fromarray(img_tilt1)
# path='/home/aiofm/DiffernetNetDiferentTreangth/15e-16/DongTaiInput/'
# image.save(path+'24.png')
###################################################################################


# img_tilt, _ = util.genTiltImg(img, param_obj)  # generating the tilt-only image
# image_T = (img_tilt * 255).astype(np.uint8)
# image = Image.fromarray(image_T)
# image.save('/home/aiofm/Input_TiltBlurPic_15e-16/Rat_14_T.png')


img_blur = util.genBlurImage(param_obj, img)
# img_blur = util.genBlurImage(param_obj, img)

img_blur = (img_blur * 255).astype(np.uint8)
image = Image.fromarray(img_blur)
image.save('/home/aiofm/Input_TiltBlurPic_15e-16/Rat_14_TB.png')

# plt.imshow(img_tilt,cmap='gray',vmin=0,vmax=1)
# plt.show()
plt.imshow(img_blur , vmin=0, vmax=1)
plt.axis('off')
plt.show()