"""SimpleUNet reconstructed from the checkpoint's state_dict layout.

enc1.net.{0:conv,1:bn,3:conv,4:bn} -> [Conv,BN,ReLU,Conv,BN,ReLU]
up{1,2} are ConvTranspose2d(k=2,s=2); dec takes the concatenated skip.
out is a 1x1 conv to 3 channels. Verified by loading with strict=True.
"""
import torch, torch.nn as nn

class Block(nn.Module):
    def __init__(s, i, o):
        super().__init__()
        s.net = nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(True),
                              nn.Conv2d(o, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(True))
    def forward(s, x): return s.net(x)

class SimpleUNet(nn.Module):
    def __init__(s, ch=3, base=32):
        super().__init__()
        b = base
        s.enc1, s.enc2, s.bott = Block(ch, b), Block(b, 2*b), Block(2*b, 4*b)
        s.up2 = nn.ConvTranspose2d(4*b, 2*b, 2, 2)
        s.dec2 = Block(4*b, 2*b)
        s.up1 = nn.ConvTranspose2d(2*b, b, 2, 2)
        s.dec1 = Block(2*b, b)
        s.out = nn.Conv2d(b, ch, 1)
        s.pool = nn.MaxPool2d(2)
    def forward(s, x):
        e1 = s.enc1(x); e2 = s.enc2(s.pool(e1)); bt = s.bott(s.pool(e2))
        d2 = s.dec2(torch.cat([s.up2(bt), e2], 1))
        d1 = s.dec1(torch.cat([s.up1(d2), e1], 1))
        return torch.sigmoid(s.out(d1))   # final sigmoid: recovered empirically,
        # the raw out-conv is zero-mean std~1 and only sigmoid maps it to a valid image

def load(path, device="cpu"):
    ck = torch.load(path, map_location=device, weights_only=False)
    sd = ck["state"] if isinstance(ck, dict) and "state" in ck else ck
    base = ck.get("base", 32) if isinstance(ck, dict) else 32
    m = SimpleUNet(3, base)
    m.load_state_dict(sd, strict=True)      # strict: any mismatch is a hard error
    return m.eval().to(device), base
