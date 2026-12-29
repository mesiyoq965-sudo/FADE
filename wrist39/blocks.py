"""Geometry-guided spectral residuals, with explicit ablations and FP32 reductions."""
import math
from functools import lru_cache

import torch
from torch import nn
from torch.nn import functional as F

STAT_NAMES = ("center", "width", "temperature", "geo", "freq", "context",
              "gamma", "fft_mix", "relative_residual",
              "axis0", "axis30", "axis60", "axis90", "axis120", "axis150",
              "gain_ll", "gain_lh", "gain_hl", "gain_hh")


def rms(x, dims=(2, 3), eps=1e-6):
    return (x.square().mean(dims, keepdim=True) + eps).sqrt()


@lru_cache(maxsize=8)
@torch.inference_mode(False)
def _grid(h, w, device, dtype):
    # Constants created during validation must also be usable in a later backward.
    y, u = torch.meshgrid(torch.arange(h, device=device, dtype=dtype),
                          torch.arange(w, device=device, dtype=dtype), indexing="ij")
    return torch.stack(((u + .5) * (2 / w) - 1, (y + .5) * (2 / h) - 1), -1)[None]


def pixel_grid(x):
    return _grid(*x.shape[-2:], x.device, x.dtype)


@lru_cache(maxsize=8)
@torch.inference_mode(False)
def _frequencies(h, w, device):
    fy = torch.fft.fftfreq(h, device=device, dtype=torch.float32)[:, None]
    fx = torch.fft.rfftfreq(w, device=device, dtype=torch.float32)[None, :]
    r2 = fx.square()+fy.square()
    cos2 = (fx.square()-fy.square())/(r2+1e-10)
    # At a self-conjugate frequency the signed axis is ambiguous.
    sin2 = (2*fx*fy/(r2+1e-10)).masked_fill((fx.abs()==.5) | (fy.abs()==.5), 0)
    return r2.sqrt(), cos2, sin2


def resample(x, offset, grid):
    h, w = x.shape[-2:]
    delta = torch.stack([offset[:, 0] * (2 / w), offset[:, 1] * (2 / h)], -1)
    return F.grid_sample(x, grid + delta, padding_mode="reflection", align_corners=False)


class Geometry(nn.Module):
    """Squared directional derivatives give an axial (pi-periodic) structure tensor."""
    def __init__(self, c):
        super().__init__()
        self.mix = nn.Conv2d(c, 1, 1, bias=False)
        nn.init.constant_(self.mix.weight, 1/c)
        kernel = torch.tensor([[-1., 0., 1.], [-2., 0., 2.], [-1., 0., 1.]])/8
        self.register_buffer("sobel", torch.stack((kernel, kernel.T))[:, None])
        self.flow = nn.Conv2d(c, 3, 3, padding=1)
        nn.init.normal_(self.flow.weight, std=.01)
        nn.init.zeros_(self.flow.bias)

    def tensor(self, x):
        z = self.mix(x)
        gx, gy = F.conv2d(F.pad(z, (1, 1, 1, 1), mode="replicate"), self.sobel).chunk(2, 1)
        terms = torch.cat((gx.square()-gy.square(), 2*gx*gy, gx.square()+gy.square()), 1)
        a, b, trace = F.avg_pool2d(terms, 3, 1, 1, count_include_pad=False).chunk(3, 1)
        power = a.square()+b.square()
        # The anisotropy vanishes in flat and isotropic regions.
        confidence = (power / (trace + 1e-5).square()).clamp(0, 1)
        mag = (power + 1e-12).sqrt()
        return a/mag, b/mag, confidence

    def offsets(self, x):
        a, b, weight = self.tensor(x)
        u, v, gate = self.flow(x).chunk(3, 1)
        u, v = u.tanh(), v.tanh()
        # Tangent projector (I - [[cos2t,sin2t],[sin2t,-cos2t]]) / 2.
        flow = torch.cat(((1-a)*u-b*v, (1+a)*v-b*u), 1) * (weight * .5)
        return 3*flow / (1+flow.square().sum(1, keepdim=True)).sqrt(), gate.sigmoid()

    def forward(self, x, grid):
        flow, gate = self.offsets(x)
        energy = flow.square().sum(1, keepdim=True)
        prompt = energy / (energy + energy.mean((2, 3), keepdim=True) + 1e-4)
        return x + gate*(resample(x, flow, grid)-x), prompt


class Haar(nn.Module):
    """Orthonormal analysis/synthesis with learnable, per-sample subband gains."""
    def __init__(self, c):
        super().__init__()
        bank = torch.tensor([[1., 1., 1., 1.], [1., 1., -1., -1.],
                             [1., -1., 1., -1.], [1., -1., -1., 1.]])
        self.register_buffer("bank", bank.reshape(4, 1, 2, 2).repeat(c, 1, 1, 1)/2)
        self.gate = nn.Conv2d(4*c, 4*c, 1, groups=c)
        self.collect = False

    def forward(self, x, neutral=False):
        h, w = x.shape[-2:]
        z = F.pad(x, (0, w%2, 0, h%2), mode="replicate")
        coeff = F.conv2d(z, self.bank, stride=2, groups=x.size(1))
        if not neutral:
            desc = rms(coeff).log1p()
            gain = 1 + .5*self.gate(desc).tanh()
            if self.collect:
                self.gains = gain.detach().reshape(-1, 4).mean(0)
            coeff = coeff * gain
        out = F.conv_transpose2d(coeff, self.bank, stride=2, groups=x.size(1))
        return out[..., :h, :w]


class Spectral(nn.Module):
    """Real, centrosymmetric frequency gains preserve Hermitian symmetry."""
    def __init__(self, c):
        super().__init__()
        d = max(8, c//4)
        self.qkv = nn.Conv2d(c, 3*d, 1, bias=False)
        self.out = nn.Conv2d(d, c, 1, bias=False)
        self.bands = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Conv2d(c, d, 1), nn.SiLU(),
                                   nn.Conv2d(d, 9, 1))
        angles = torch.arange(6)*math.pi/6
        self.register_buffer("axes", torch.stack(((2*angles).cos(), (2*angles).sin())))
        self.wave = Haar(c)
        self.mix = nn.Parameter(torch.tensor(math.log(1.5)))
        self.collect = False
        self.stats = None

    def mask(self, x):
        radius, cos2, sin2 = _frequencies(*x.shape[-2:], x.device)
        params = self.bands(x)
        center, width, temp = params[:, :3].sigmoid().chunk(3, 1)
        center, width, temp = .02+.58*center, .04+.36*width, .3+1.2*temp
        weights = params[:, 3:, 0, 0].softmax(1)
        direction = (weights @ self.axes.T)[:, :, None, None]
        angular = 1 + .75*(direction[:, :1]*cos2 + direction[:, 1:]*sin2)
        radial = (-.5*((radius-center)/width).square()).exp()
        if self.collect:
            self.stats = torch.cat((center, width, temp), 1).detach().mean((0, 2, 3))
            self.angular_weights = weights.detach().mean(0)
        return (.1 + .9*radial)*angular, temp

    def fourier(self, x, prompt, strength=None):
        shape = x.shape[-2:]
        q, k, v = torch.fft.rfft2(self.qkv(x), norm="ortho").chunk(3, 1)
        mask, temp = self.mask(x)
        # Bounded normalized correlation avoids QK saturation at the DC bin.
        corr = (q*k.conj()).real / ((q.abs().square()+1e-5)*(k.abs().square()+1e-5)).sqrt()
        gain = (corr/temp).sigmoid()*mask
        if prompt is not None:
            if strength is not None:
                prompt = prompt.detach()
            centered = prompt - prompt.mean((2, 3), keepdim=True)
            mag = torch.fft.rfft2(centered, norm="ortho").abs()
            unit = mag/(mag + mag.mean((2, 3), keepdim=True) + 1e-5)
            if strength is None:
                gain = gain * (1 + .5*unit)
            else:
                # Center non-DC bins only. Never inject a constant Fourier bias.
                valid = (_frequencies(*shape, x.device)[0] > 0).to(unit.dtype)
                mu = (unit*valid).sum((2,3),keepdim=True)/max(1,unit.size(2)*unit.size(3)-1)
                gain = gain * (1 + strength*(unit-mu)*valid)
        y = torch.fft.irfft2(v * gain, s=shape, norm="ortho")
        if prompt is not None:
            # Restore position information lost in the magnitude-only path.
            y = y * (1 + (.5 if strength is None else strength)*centered)
        return self.out(y)

    def forward(self, x, prompt, strength=None):
        self.wave.collect = self.collect
        f, w = self.fourier(x, prompt, strength), self.wave(x)
        a = self.mix.sigmoid()
        return a*f + (1-a)*w


class Context(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.split = nn.Conv2d(c, 2*c, 1, bias=False)
        self.h = nn.Conv2d(c, c, (1, 7), padding=(0, 3), groups=c)
        self.v = nn.Conv2d(c, c, (7, 1), padding=(3, 0), groups=c)
        self.coord = nn.Parameter(torch.zeros(1, c, 1, 1))

    def forward(self, x, freq, grid, strength=None):
        v, g = self.split(x).chunk(2, 1)
        if freq is not None:
            energy = rms(freq if strength is None else freq.detach(), (1,))
            mean = energy.mean((2, 3), keepdim=True)
            if strength is None:
                g = g + (energy/mean-1).tanh()
            else:
                unit = energy/(energy+mean)
                g = g + strength*(unit-unit.mean((2,3),keepdim=True))
        pos = grid.square().sum(-1).unsqueeze(1)
        return (F.silu(self.h(v)+self.v(v)) + self.coord*pos)*g.sigmoid()


class WristBlock(nn.Module):
    """A/B/C/D retain all branches and toggle only cross-branch signals."""
    def __init__(self, c, mode="full", gamma=.06, center_residual=False, links="legacy"):
        super().__init__()
        if mode not in ("independent", "geometry", "context", "full") or not 0 < gamma < .5:
            raise ValueError("Expected a valid enhanced mode and 0 < gamma < 0.5")
        self.use_geo = mode in ("geometry", "full")
        self.use_context = mode in ("context", "full")
        self.center_residual = center_residual
        if links not in ("legacy","bounded"):
            raise ValueError("Unknown link design")
        self.link_logits = nn.Parameter(torch.zeros(2)) if links == "bounded" else None
        self.geo, self.freq, self.ctx = Geometry(c), Spectral(c), Context(c)
        self.fuse = nn.Conv2d(3*c, 3, 1)
        self.pyramid = nn.Conv2d(3*c, c, 1, groups=1, bias=False)
        self.project = nn.Conv2d(c, c, 1, bias=False)
        self.gamma_logit = nn.Parameter(torch.tensor(math.log(gamma/(.5-gamma))))
        self.stats = None

    @property
    def gamma(self):
        return .5*self.gamma_logit.sigmoid()

    def residual(self, x):
        grid = pixel_grid(x)
        geo, prompt = self.geo(x, grid)
        a,b = (None,None) if self.link_logits is None else self.link_logits.tanh().unbind()
        freq = self.freq(x, prompt if self.use_geo else None, None if a is None else .25*a)
        ctx = self.ctx(x, freq if self.use_context else None, grid, None if b is None else .5*b)
        weights = self.fuse(torch.cat((geo, freq, ctx), 1)).softmax(1)
        y = weights[:, :1]*geo + weights[:, 1:2]*freq + weights[:, 2:]*ctx
        scales = [F.interpolate(F.avg_pool2d(x, k, k, ceil_mode=True), size=x.shape[-2:],
                                mode="bilinear", align_corners=False) for k in (2, 4)]
        y = y + .25*self.pyramid(torch.cat([x, *scales], 1))
        dist = (y-y.mean((2, 3), keepdim=True)).square()
        y = y * (.5 + dist/(4*(dist.mean((2, 3), keepdim=True)+1e-5))).sigmoid()
        y = self.project(y/rms(y, (1,)))
        if self.center_residual:
            # Orthogonal projection onto the zero spatial mean subspace, before scaling.
            y = y - y.mean((2, 3), keepdim=True)
        # Per sample and channel: ||delta|| <= gamma * ||x||, including x=0.
        px, py = x.square().mean((2, 3), keepdim=True), y.square().mean((2, 3), keepdim=True)
        scale = px / ((px + 1e-8)*(px + py + 1e-8)).sqrt()
        delta = self.gamma * scale * y
        if self.freq.collect:
            self.stats = torch.cat((self.freq.stats, weights.detach().mean((0, 2, 3)),
                torch.stack((self.gamma.detach(), self.freq.mix.detach().sigmoid(),
                             delta.detach().norm()/(x.detach().norm()+1e-6))),
                self.freq.angular_weights, self.freq.wave.gains))
        return delta

    def forward(self, x):
        with torch.autocast(device_type=x.device.type, enabled=False):
            out = x.float() + self.residual(x.float())
        return out.to(x.dtype)
