import os


txt='/media/aiofm/F/20240920OnlyTilt/15e-16/Input_25/val.txt'

save_txt='/media/aiofm/F/20240920OnlyTilt/15e-16/Input_1/val.txt'

if os.path.exists(save_txt):  # 如果文件存在
        os.remove(save_txt)

fh = open(txt, 'r')
num=0

for line in fh:  # 迭代该列表#按行循环txt文本中的内
    imgs = []
    line = line.strip('\n')
    line = line.rstrip('\n')
    line = line.rstrip(' ')
    # 删除 本行string 字符串末尾的指定字符，这个方法的详细介绍自己查询python
    words = line.split()
    # 用split将该行分割成列表  split的默认参数是空格，所以不传递任何参数时分割空格
    # imgs.append((words[0],words[1],words[2],words[3],words[4], words[25], words[26], words[27], words[28], words[29]))
    # imgs.append(
    #     (words[0], words[1], words[2], words[3], words[4],words[5], words[6], words[7], words[8], words[9],words[10],
    #      words[25], words[26], words[27], words[28], words[29],words[30], words[31], words[32], words[33], words[34],words[35]))

    imgs.append(
        (words[0],
         words[25]))


    with open(save_txt, "a") as file:
        for x in imgs[0]:
            file.write(x + " ")

        file.write('\n')

    num+=1

    print(num)