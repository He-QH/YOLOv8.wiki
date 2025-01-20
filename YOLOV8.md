## C3模块：假如输入为x，拼接 CBS(x) 和 Bottleneck（ CBS(x)），最后对拼接的结果再进行CBS.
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
## Bottleneck模块：分为两种，shortcut为True，则进行add；shortcut为False，则不进行add。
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
C2F模块：假如输入为x，先将x进行split分成两部分。一部分直接参与后续的拼接，另一部分进入Bottleneck模块。Bottleneck部分与C3不同的是：Bottleneck部分既直接参与后续的拼接，又同时输出到后面的Bottleneck模块。
![](https://img-blog.csdnimg.cn/fd0f0478141f44d8a2125c868bc87364.png)

![](https://img-blog.csdnimg.cn/d9c1cd6e83a747b8b9c114e0f8cb3e6e.png#pic_center)