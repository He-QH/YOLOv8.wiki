# Backbone：Darknet-53
## 结果输出：
最后检测头的两个C3模块和一个1*1的卷积，1*1卷积的作用就和全连接差不多。
输出20*20、40*40、80*80的特征图，每个cell只有一个预测框，预测框的中心点在cell的中心点，中心点位置坐标为（0.5.,0.5）（0.5.,1.5）……    每个特征图的最终输出为20*20*（4*16）*分类概率，4*16是rltb（右左上下）的DFL概率分布。直接输出的是16个概率值，概率值经过DFL计算（0.05*1+0.09*2+...+0.2*15）得到rltb的实际值。

## 卷积模块的改变
### C3模块：假如输入为x，拼接 CBS(x) 和 Bottleneck（ CBS(x)），最后对拼接的结果再进行CBS.
```
class C3(nn.Module):
    # CSP Bottleneck with 3 convolutions
    def __init__(self, c1, c2, n=1, shortcut=True, g=1, e=0.5):  # ch_in, ch_out, number, shortcut, groups, expansion
        super(C3, self).__init__()
        c_ = int(c2 * e)  # hidden channels
        self.cv1 = Conv(c1, c_, 1, 1) # 1*1卷积，用于降维（这里的Conv是CBS）
        self.cv2 = Conv(c1, c_, 1, 1) # 1*1卷积，用于降维（这里的Conv是CBS）
        self.cv3 = Conv(2 * c_, c2, 1)  #  # 最后的1*1卷积，用于合并输出通道
        # 创建 n 个 Bottleneck层
        self.m = nn.Sequential(*[Bottleneck(c_, c_, shortcut, g, e=1.0) for _ in range(n)])
        # self.m = nn.Sequential(*[CrossConv(c_, c_, 3, 1, g, 1.0, shortcut) for _ in range(n)])

    def forward(self, x):
        return self.cv3(torch.cat((self.m(self.cv1(x)), self.cv2(x)), dim=1))
```
### Bottleneck模块：分为两种，shortcut为True，则进行add；shortcut为False，则不进行add。
```
class Bottleneck(nn.Module):
    # Standard bottleneck
    def __init__(self, c1, c2, shortcut=True, g=1, e=0.5):  # ch_in, ch_out, shortcut, groups, expansion
        super(Bottleneck, self).__init__()
        c_ = int(c2 * e)  # hidden channels
        self.cv1 = Conv(c1, c_, 1, 1) # 1*1卷积，用于降维（这里的Conv是CBS）
        self.cv2 = Conv(c_, c2, 3, 1, g=g) # 3*1卷积，用于提取特征（这里的Conv是CBS）
        # 当shortcut 为true且c1 == c2时，进行add
        self.add = shortcut and c1 == c2

    def forward(self, x):
        return x + self.cv2(self.cv1(x)) if self.add else self.cv2(self.cv1(x))
```
### C2F模块：假如输入为x，先将x进行split分成两部分。一部分直接参与后续的拼接，另一部分进入Bottleneck模块。Bottleneck部分与C3不同的是：Bottleneck部分既直接参与后续的拼接，又同时输出到后面的Bottleneck模块。C2f与C2相比，每个Bottleneck的输出都会被Concat到一起。


![](https://img-blog.csdnimg.cn/d9c1cd6e83a747b8b9c114e0f8cb3e6e.png#pic_center)
## 预测框的改变：
V5版本每个特征图的cell预测三个预测框，V8每个特征图的cell只预测一个预测框，并使用Anchor-free的策略。
### Anchor-Based：
通过K_Means聚类等方法获取训练集中的锚框的宽高，显然，由于Anchor-Based对框形状的预先定义，使其在确定的数据环境中有极好的表现，在学术研究或固定环境检测中有较好的发挥。而也因为这点，在面对复杂环境时——如物体重叠等，Anchor-Based对物体的表达能力会较为吃力。
### Anchor-free：
不需要再手动设计宽高，将预测框的中心点定在cell的中心点，而不是cell的左上角，从输出“锚框大小偏移量(offest)”变为 "预测目标框左、上、右、下边框距目标中心点的距离(ltrb = left, top, right, bottom)"。
## DFL：
之前版本的bbox预测是狄拉克分布， 狄拉克分布可以认为在一个点概率密度为无穷大，其他点概率密度为0，这是一种极端地认为离散的标签时绝对正确的。而DFL是学习0~15的概率，在真实场景中，物体边界并非是十分明确的，因此学习一个宽范围的分布更为合理。具体计算是将每个下标与对应的概率值相乘，然后将所有结果相加。

### DFL的Reg_max：
需要额外指出的是，DFL有一个隐藏的超参数——Reg_max。
这个参数代表了“输出特征图中，ltrb预测的最大范围”。默认值为16，即能表示16个特征图单元所映射的实际距离。在v8中，最大下采样倍数为20。即在默认环境——640 x 360下，DFL能表达的最大单边距离为：320。能够覆盖此分辨率下的所有目标。但此超参数Reg_max是固定值——16，如果你的输入是640，最大下采样到20 x 20的特征图，那么16是够用的。如果输入没有resize或者超过了640则需设置这个Reg_max参数，否则如果目标尺寸还大，将无法拟合到这个偏移量。如1280 x 1280的图片，目标1280 x 960，最大下采样32倍，1280/32/2=20 > 16(除以2是因为ltrb是一半的宽高)，超过了DFL的reg_max范围。同理，输入图像小于512 x 512，那下采样32倍后，特征图尺度就小于16，Reg_max就需要设定一个更小的值。个人理解：检测大图大目标/小图小目标时，要调整Reg_max。
## head的改变：
1. objness的取消，之前除了预测结果除了预测框还有objness还有分类概率，其实只需要预测框的结果和分类概率就够了，objness的存在意义不大。
2. 从原先的耦合头变成了解耦头，一个head做目标识别，用Bbox Loss来衡量。损失函数包括两部分CIoU和DFL；一个head做分类，用用BCE 二分类交叉熵损失函数 衡量,实际用的是VFL（Varifocal Loss）。
个人理解：V5版本是预测框的结果和分类概率使用了相同的特征，V8是相同的特征复制成两份分别又进行2*CBS+Conv，然后一份输出预测框的结果，另一份输出分类概率。
## CIOU loss和(IOU)交并比：
v5使用的CIOU loss用以令锚框更加接近标签值的损失，在(IOU)交并比损失上加上了宽高比的判据，从而更好在三种几何参数：重叠面积、中心点距离、长宽比上拟合目标框。v8的CIOU使用方式与v5保持一致。
## 正负样本匹配：
V5版本的正负样本是靠预测框和gt_box的IUO交并比来确定的，V8不一样。
Step1：解析预测框坐标（l,t,r,b）
Step2：粗晒正样本，三个特征图在groundtruth_box范围内的anchor_point都作为正样本
Step3：根据上一步筛选出的正样本和gt_box计算CIOU，利用每个预测框的CIOU和概率计算alignment_metrics，选择分数最高的10个候选框作为正样本。
Step4：一个anchor_point可能匹配到多个gt_box，仅保留最大CIOU的那个匹配。
## 损失函数：
利用正负样本计算loss
类别损失：用sigmoid对每个类别输出值计算概率，然后BCE（二元交叉熵损失）计算损失值。
定位损失：CIOU、DFL（分布焦点损失）
三个损失分别再乘不同的权重，然后相加就是一个输出的损失。
DFL损失：获取groundtruth_box的l,t,r,b，然后对l,t,r,b上下取整，如3.2上下取整得到3、4，然后获取预测框l,t,r,b，3、4的概率，然后计算3.2和3、4的差值作为权重。
## 训练的改变：
在最后10轮关闭mosaic增强
Mosaic 数据增强是一种将四张不同大小和位置的图片拼接成一张大图的方法。这种操作能够提供丰富的上下文信息，并且有助于模型学习到物体之间的相对位置关系。然而，随着训练的进行，模型已经逐渐学会了如何处理这些增强后的图像。在这种情况下，继续使用 Mosaic 数据增强可能反而会干扰模型对原始数据的理解，从而影响其性能。
关闭最后10个epoch的Mosaic数据增强操作，可以让模型专注于处理原始数据，从而更好地捕捉到对象的特征和空间关系。这样，模型在验证集上的表现可能会有所提升，因为它是基于更干净、未经增强的数据进行评估的。

