# -*- coding utf-8 -*-
# @Time  :2022/11/3 10:13
# @Author:程久明
#目标：对清晰图像进行迷糊化处理,保存模糊后的图像和模糊倾斜后的图像。。

from matplotlib import pyplot as plt
import numpy as np
import math
from PIL import Image
from scipy import integrate
import TurbSim_v1_main as util
import os
import random

def SimTiltBlur(PathList,type,param_obj):
    image_in=[]
    image_out=[]
    image_tilt = []
    for item in PathList:
        if (type == 0):
            # Cn2 = random.uniform(1e-17, 1e-16)
            Cn2 = 2e-16;
        elif (type == 1):
            Cn2 = 5e-16;
        else:
            Cn2 = 5e-15;

        def f1(z):
            return (z / param_obj['L']) ** (5 / 3);

        integ, _ = integrate.quad(f1, 0, param_obj['L']);

        r0 = ((0.423 * (2 * np.pi / param_obj['wvl']) ** 2) * Cn2 * integ) ** (-3 / 5);  # 大气相干长度(也称：Fried参数). D/r0的大小相当重要

        param_obj['Cn2'] = Cn2  # 大气折射率结构参数
        param_obj['r0'] = r0  # 相干长度
        param_obj['Dr0'] = param_obj['D'] / r0  # 孔径与相干长度之比

        # 对图像进行截取
        img_in = Image.open(item);
        img_in = img_in.resize((param_obj['N'], param_obj['N']));
        image_in.append(img_in)

        I = np.asfarray(img_in);

        # 先倾斜再模糊
        img_tilt, _ = util.genTiltImg(I, param_obj)
        img_blur = util.genBlurImage(param_obj, img_tilt)

        img_blur = Image.fromarray(np.uint8(img_blur));
        img_blur = img_blur.convert('RGB')
        image_out.append(img_blur)
        print('已读取：'+item)

    return image_in,image_out

def SimTilt(PathList,type,param_obj):
    image_in=[]
    image_out=[]
    for item in PathList:
        # if (type == 0):
        #     # Cn2 = random.uniform(1e-17, 1e-16)
        #     Cn2 = 2e-16;
        # elif (type == 1):
        #     Cn2 = 5e-16;
        # else:
        #     Cn2 = 5e-15;
        #
        # def f1(z):
        #     return (z / param_obj['L']) ** (5 / 3);
        #
        # integ, _ = integrate.quad(f1, 0, param_obj['L']);
        #
        # r0 = ((0.423 * (2 * np.pi / param_obj['wvl']) ** 2) * Cn2 * integ) ** (-3 / 5);  # 大气相干长度(也称：Fried参数). D/r0的大小相当重要
        #
        # param_obj['Cn2'] = Cn2  # 大气折射率结构参数
        # param_obj['r0'] = r0  # 相干长度
        # param_obj['Dr0'] = param_obj['D'] / r0  # 孔径与相干长度之比

        # 对图像进行截取
        img_in = Image.open(item);
        img_in = img_in.resize((param_obj['N'], param_obj['N']));
        image_in.append(img_in)

        I = np.asfarray(img_in);

        # 倾斜
        img_tilt, _ = util.genTiltImg(I, param_obj)

        img_tilt = Image.fromarray(np.uint8(img_tilt));
        # img_tilt = img_tilt.convert('RGB')
        image_out.append(img_tilt)
        # print('已读取：'+item)

    return image_in,image_out

def MakeTrainTestTxt(TrainPicturePath,ValPicturePath,TestPicturePath,type,param_obj):

    if (type == 0):
        SavePath = "/media/aiofm/F/20240920OnlyTilt/1e-16/Input_25"
    elif (type == 1):
        SavePath = "/media/aiofm/F/20240920OnlyTilt/5e-16/Input_25"
    else:
        SavePath = "/media/aiofm/F/20240920OnlyTilt/15e-16/Input_25"

    TrainPathTxt=SavePath+'/train.txt'
    ValPathTxt=SavePath+'/val.txt'
    TestPathTxt=SavePath+'/test.txt'




    #MaxTrainNum
    MaxTrainNum=10000
    MaxValNum=1000
    MaxTestNum=2000

    TrainNum=0
    ValNum=0
    TestNum=0

    # # 第一步，读取训练集的图像,倾斜模糊后，保存原始和湍流合成图像,生成文本文件
    # # -*- coding: utf-8 -*-
    # L = []
    # OriginSavePath = []
    # T_B_SavrPath = []
    #
    # if os.path.exists(TrainPathTxt):  # 如果文件存在
    #     os.remove(TrainPathTxt)
    #
    # Last_num = 0
    # New_mum = 0
    # for Path in TrainPicturePath:
    #     for item in os.listdir(Path):
    #
    #         frames = 25
    #         for root, dirs, files in os.walk(os.path.join(Path, item)):
    #             files = sorted(files)
    #             for file in files:
    #                 if os.path.splitext(file)[1] == '.jpg':
    #                     L.append(os.path.join(root, file))
    #                     New_mum+=1
    #
    #         Origin_img,T_img = SimTilt(L[Last_num:New_mum],type,param_obj)
    #
    #         m = Last_num
    #         for i in Origin_img:
    #             str1 = SavePath+'/Train'+'/Train_Origin_'+str(m)+'.JPEG'
    #             i.save(str1)
    #             OriginSavePath.append(str1)
    #             # print('已保存：'+str1)
    #             m += 1
    #
    #         m = Last_num
    #         for i in T_img:
    #             str1 = SavePath +'/Train'+ '/Train_T_' + str(m) + '.JPEG'
    #             i.save(str1)
    #             T_B_SavrPath.append(str1)
    #             # print('已保存：'+str1)
    #             m += 1
    #
    #         with open(TrainPathTxt, "a") as file:
    #             n = Last_num
    #             while n+frames <= New_mum:
    #                 for x in OriginSavePath[n:n+frames]:
    #                     file.write(x + " ")
    #
    #                 for y in T_B_SavrPath[n:n+frames]:
    #                     file.write(y + " ")
    #
    #                 file.write('\n')
    #                 n+=1
    #
    #                 TrainNum += 1
    #                 if TrainNum >= MaxTrainNum:
    #                     break
    #
    #         print('完成：'+item)
    #         Last_num = New_mum;
    #
    #         print('Train:'+str(TrainNum))
    #         if TrainNum>=MaxTrainNum:
    #             break
    #
    #
    #     print('完成所有'+Path)
    #     if TrainNum >= MaxTrainNum:
    #         break
    #
    # print('完成训练集')

    # 第二步，读取评估集的图像,倾斜后，保存原始和湍流合成图像,生成文本文件
    L = []
    OriginSavePath = []
    T_B_SavrPath = []
    if os.path.exists(ValPathTxt):  # 如果文件存在
        os.remove(ValPathTxt)


    Last_num = 0
    New_mum = 0
    for item in os.listdir(ValPicturePath[0]):
        for root, dirs, files in os.walk(os.path.join(ValPicturePath[0], item)):

            frames = 25
            files = sorted(files)
            for file in files:
                if os.path.splitext(file)[1] == '.jpg':
                    L.append(os.path.join(root, file))
                    New_mum += 1

        Origin_img, T_img = SimTilt(L[Last_num:New_mum], type, param_obj)
        m = Last_num
        for i in Origin_img:
            str1 = SavePath +'/Val'+ '/Val_Origin_' + str(m) + '.JPEG'
            i.save(str1)
            OriginSavePath.append(str1)
            # print('已保存：'+str1)
            m += 1

        m = Last_num
        for i in T_img:
            str1 = SavePath +'/Val'+ '/Val_T_' + str(m) + '.JPEG'
            i.save(str1)
            T_B_SavrPath.append(str1)
            # print('已保存：'+str1)
            m += 1

        with open(ValPathTxt, "a") as file:
            n = Last_num
            while n + frames <= New_mum:
                for x in OriginSavePath[n:n+frames]:
                    file.write(x + " ")

                for y in T_B_SavrPath[n:n+frames]:
                    file.write(y + " ")

                file.write('\n')
                n += 1

                ValNum += 1

                print('Val:' + str(ValNum))
                if ValNum >= MaxValNum:
                    break

        # print('完成：' + item)
        Last_num = New_mum;

        if ValNum >= MaxValNum:
            break

    print('完成评估集')

    # # 第三步，读取测试集的图像,倾斜模糊后，保存原始和湍流合成图像，生成文本文件
    # L = []
    # OriginSavePath = []
    # T_B_SavrPath = []
    #
    # if os.path.exists(TestPathTxt):  # 如果文件存在
    #     os.remove(TestPathTxt)
    #
    # Last_num = 0
    # New_mum = 0
    # for item in os.listdir(TestPicturePath[0]):
    #     for root, dirs, files in os.walk(os.path.join(TestPicturePath[0], item)):
    #         frames = 25
    #         files = sorted(files)
    #         for file in files:
    #             if os.path.splitext(file)[1] == '.jpg':
    #                 L.append(os.path.join(root, file))
    #                 New_mum += 1
    #
    #     Origin_img, T_img = SimTilt(L[Last_num:New_mum], type, param_obj)
    #
    #     m = Last_num
    #     for i in Origin_img:
    #         str1 = SavePath +'/Test'+ '/Test_Origin_' + str(m) + '.JPEG'
    #         i.save(str1)
    #         OriginSavePath.append(str1)
    #         # print('已保存：'+str1)
    #         m += 1
    #
    #     m = Last_num
    #     for i in T_img:
    #         str1 = SavePath +'/Test'+ '/Test_T_' + str(m) + '.JPEG'
    #         i.save(str1)
    #         T_B_SavrPath.append(str1)
    #         # print('已保存：'+str1)
    #         m += 1
    #
    #     with open(TestPathTxt, "a") as file:
    #         n = Last_num
    #         while n + frames <= New_mum:
    #             for x in OriginSavePath[n:n+frames]:
    #                 file.write(x + " ")
    #
    #             for y in T_B_SavrPath[n:n+frames]:
    #                 file.write(y + " ")
    #
    #             file.write('\n')
    #             n += 1
    #
    #             TestNum += 1
    #             print('完成test:' + str(TestNum))
    #             if TestNum >= MaxTestNum:
    #                 break
    #
    #     print('完成：' + item)
    #     Last_num=New_mum;
    #
    #     if TestNum >= MaxTestNum:
    #         break

    print('完成测试集')

    print("完成所有图片和txt文件的存储")

if __name__ == '__main__':
    # 各个模拟参数如下：
    N = 512  # 图片的尺寸 -- 假设图片为方型 单位(像素)
    D = 0.305  # 光学系统的口径 单位(米)
    L = 7000  # 传播距离 单位(米)
    wvl = 0.525e-6  # 平均波长 单位(米)-- 通常，在光谱中间适当的位置就足够了
    obj_size = N * L * wvl / (2 * D);  # 目标平面的尺寸大小，单位(米)
    Cn2 = 15e-16;  # 大气结构参数Cn2 单位(m^(-2/3))

    def f1(z):
        return (z / L) ** (5 / 3);

    integ, _ = integrate.quad(f1, 0, L);
    r0 = ((0.423 * (2 * math.pi / wvl) ** 2) * Cn2 * integ) ** (-3 / 5);  # 大气相干长度(也称：Fried参数). D/r0的大小相当重要

    param_obj = util.p_obj(N, D, L, r0, wvl, obj_size)  # 生成参数对象时，会在此函数中计算其他一些内容，有关详细信息，请参阅def

    S = util.gen_PSD(param_obj)  # 生成功率谱密度 PSD
    param_obj['S'] = S  # 为方便起见，将PSD附加到参数对象

    TrainPathList = ["/media/aiofm/F/GOT-10KDataSet/full_data/train_data/GOT-10k_Train_split_04",
                "/media/aiofm/F/GOT-10KDataSet/full_data/train_data/GOT-10k_Train_split_11",
                "/media/aiofm/F/GOT-10KDataSet/full_data/train_data/GOT-10k_Train_split_15"
                ]

    ValPathList = [
                "/media/aiofm/F/GOT-10KDataSet/full_data/test_data/test"
                ]

    TestPathList = [
                "/media/aiofm/F/GOT-10KDataSet/full_data/val_data/val"
                ]

    # MakeTrainTestTxt参数：原始图片路径，湍流大小0是低强度湍流Cn2=e-17到e-16,1是中强度Cn2=e-16到e-15,2是高强度e-15到e-14，
    MakeTrainTestTxt(TrainPathList,ValPathList,TestPathList,2 , param_obj);
