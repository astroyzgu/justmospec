#!/usr/bin/env python
# Licensed under a 3-clause BSD style license - see LICENSE
# -*- coding: utf-8 -*-
"""1D mock-spectrum pipeline: generate, observe with JUST ETC, fit redshift.

Run from this directory (``just_mospec/tutorial/specsimu1d``) after
``readme.txt`` data are in place.

All products are written under ``--saveto``.

Example::

    python quickstart.py --nspec 100 --saveto ./mockspectra --seed 1
"""

import argparse
import os
import subprocess
import sys
import time
from datetime import datetime, timezone


TARGETID0 = 300000001
HERE = os.path.dirname(os.path.abspath(__file__))


def random_params(maker, nspec, seed, zmin=0.01, zmax=0.45):
    """Draw random BGS (z, Mr, g-r) from the template catalog."""
    import numpy as np

    rng = np.random.default_rng(int(seed))
    n_tmpl = len(maker.Mr)
    idx = rng.integers(0, n_tmpl, size=int(nspec))
    z = rng.uniform(float(zmin), float(zmax), size=int(nspec))
    Mr = np.asarray(maker.Mr[idx], dtype=float)
    color = np.asarray(maker.gr[idx], dtype=float)
    return z, Mr, color

def generate_mock(nspec, saveto, seed, zmin, zmax):
    """Step 1: random noiseless templates, written under ``saveto``."""
    import numpy as np
    from just_specsim.maker import SpectrumMaker

    os.makedirs(saveto, exist_ok=True)
    maker = SpectrumMaker()
    z, Mr, color = random_params(maker, nspec, seed, zmin=zmin, zmax=zmax)
    wave, flux, meta, objmeta = maker(
        z=z, Mr=Mr, color=color, seed=seed, saveto=saveto,
    )
    flux = np.atleast_2d(np.asarray(flux))
    print('wave', np.shape(wave), float(np.min(wave)), float(np.max(wave)))
    print('flux', np.shape(flux), float(np.min(flux)), float(np.max(flux)))
    print('z range', float(np.min(z)), float(np.max(z)))
    print('saved', saveto, sorted(os.listdir(saveto)))
    return wave, flux, meta, objmeta


def convert_observed(wave, flux, observed, t_exp, n_exp, seeing_fwhm, nproc):
    """Step 2: noiseless spectra -> JUST observed spectra for redrock."""
    from astropy.table import Table
    from just_etc import convert_to_redrock_format

    out = convert_to_redrock_format(
        wave, flux,
        output=observed,
        t_exp=t_exp,
        n_exp=n_exp,
        seeing_fwhm=seeing_fwhm,
        nproc=int(nproc),
        verbose=True,
    )
    scores = Table.read(observed, hdu='SCORES')
    print('SCORES')
    print(scores)
    return str(out)


def plot_examples(wave, flux, observed, figpath, n_show=5):
    """Save a few input vs observed example spectra."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np
    from astropy.io import fits

    flux = np.atleast_2d(np.asarray(flux))
    n_show = min(int(n_show), flux.shape[0])
    fig, axes = plt.subplots(n_show, 1, figsize=(10, 2.4 * n_show), sharex=True)
    if n_show == 1:
        axes = [axes]
    with fits.open(observed) as hdul:
        for i, ax in enumerate(axes):
            ax.plot(wave, flux[i], color='0.7', lw=0.8, label='input (noiseless)')
            for band, color in zip(('B', 'R', 'Z'), ('C0', 'C2', 'C3')):
                w = hdul['%s_WAVELENGTH' % band].data
                f = np.atleast_2d(hdul['%s_FLUX' % band].data)[i]
                ax.plot(w, f, color=color, lw=0.7, label='%s mock' % band)
            ax.set_ylabel('flux')
            if i == 0:
                ax.legend(ncol=4, fontsize=8)
    axes[-1].set_xlabel('wavelength [A]')
    fig.tight_layout()
    fig.savefig(figpath, dpi=120)
    plt.close(fig)
    print('saved', figpath)


def run_redrock(observed, outfile, details, nproc):
    """Step 3: spectroscopic redshift with rrdesi."""
    cmd = [
        'rrdesi', '-i', observed,
        '--details', details,
        '--outfile', outfile,
        '--mp', str(int(nproc)),
    ]
    print(' '.join(cmd))
    subprocess.check_call(cmd)


def success_stats(redrock, meta_file, fig_mag, fig_dz):
    """Step 4: redshift success rate vs MAG and dz histogram."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np
    from astropy.table import Table, join

    zcat = Table.read(redrock, hdu='REDSHIFTS')
    fmap = Table.read(redrock, hdu='FIBERMAP')
    meta = Table.read(meta_file)

    obj = np.char.decode(np.asarray(fmap['OBJTYPE']).astype('S'), 'ascii')
    tgt = fmap[obj == 'TGT'][['TARGETID', 'OBJTYPE']].copy()

    rows = np.asarray(tgt['TARGETID'], dtype=np.int64) - TARGETID0
    tgt['REDSHIFT'] = np.asarray(meta['REDSHIFT'][rows], dtype=float)
    tgt['MAG'] = np.asarray(meta['MAG'][rows], dtype=float)

    t = join(
        tgt,
        zcat[['TARGETID', 'Z', 'ZWARN', 'DELTACHI2', 'SPECTYPE']],
        keys='TARGETID',
        join_type='left',
    )

    success = (t['ZWARN'] == 0) & (t['DELTACHI2'] > 40)
    t['SUCCESS'] = success
    t['DZ'] = np.asarray(t['Z'], dtype=float) - np.asarray(t['REDSHIFT'], dtype=float)

    n_tgt = len(t)
    n_success = int(np.count_nonzero(success))
    rate = n_success / float(n_tgt) if n_tgt else np.nan
    print('N_TGT =', n_tgt, 'N_success =', n_success, 'rate =', rate)
    print(t)

    mag = np.asarray(t['MAG'], dtype=float)
    bins = np.arange(np.floor(np.nanmin(mag)), np.ceil(np.nanmax(mag)) + 0.5, 0.5)
    centers, rates = [], []
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = (mag >= lo) & (mag < hi)
        if np.any(m):
            centers.append(0.5 * (lo + hi))
            rates.append(success[m].mean())

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(centers, rates, 'o-')
    ax.set_xlabel('MAG')
    ax.set_ylabel('redshift success rate')
    ax.set_ylim(0, 1.05)
    ax.grid(True, alpha=0.3)
    ax.set_title('TGT success vs MAG  (N=%d)' % n_tgt)
    fig.tight_layout()
    fig.savefig(fig_mag, dpi=120)
    plt.close(fig)
    print('saved', fig_mag)

    dz_all = np.asarray(t['DZ'], dtype=float)
    dz_ok = np.asarray(t['DZ'][t['SUCCESS']], dtype=float)
    clip = 0.01
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    for ax, arr, title in [
        (axes[0], dz_all, 'all TGT (N=%d)' % n_tgt),
        (axes[1], dz_ok, 'success only (N=%d)' % n_success),
    ]:
        a = arr[np.isfinite(arr)]
        a = a[(a > -clip) & (a < clip)]
        if len(a):
            ax.hist(a, bins=min(80, max(10, len(a))), histtype='step', density=True)
        ax.axvline(0, color='k', lw=0.8)
        ax.set_xlabel(r'$z_\mathrm{RR} - z_\mathrm{true}$')
        ax.set_title(title)
        ax.grid(True, alpha=0.3)
    axes[0].set_ylabel('density')
    fig.tight_layout()
    fig.savefig(fig_dz, dpi=120)
    plt.close(fig)
    print('saved', fig_dz)
    return t


def parse_args(argv):
    p = argparse.ArgumentParser(
        formatter_class=argparse.RawDescriptionHelpFormatter,
        description="""\
随机生成 BGS 无噪声光谱，经 JUST ETC 做成观测光谱，再用 redrock 拟合红移，
并统计成功率。对应 tutorial/specsimu1d/quickstart.ipynb 的整套流程。

运行前
  在 tutorial/specsimu1d 目录下准备 data/ 与 DESI_templates/（见 readme.txt）。
  需要 just_specsim、just_etc、rrdesi（redrock）。

流程
  1. 从 BGS 模板库随机抽取 (Mr, g-r)，红移在 [--zmin, --zmax] 内均匀抽样，
     调用 SpectrumMaker 生成 noiseless 光谱。
  2. just_etc.convert_to_redrock_format 加入曝光噪声，写成 DESI/redrock 格式。
  3. rrdesi 拟合光谱红移。
  4. 以 ZWARN==0 且 DELTACHI2>40 计成功，画出 success vs MAG 与 dz 分布。

输出（全部写在 --saveto）
  spectra.fits, meta.fits, objmeta.fits   无噪声输入
  observed-spectra.fits                   JUST 观测光谱
  redrock.fits, rrdetails.h5              红移结果
  example-spectra.png                     若干输入 vs 观测示例
  success_vs_mag.png, dz_hist.png         成功率统计图
  runtime.txt                             各步骤与总运行时间（秒）

示例
  python quickstart.py --nspec 100 --saveto ./mockspectra --nproc 4
  python quickstart.py --nspec 2 --saveto ./test --nproc 1
""",
    )
    p.add_argument('--nspec', type=int, default=100,
                   help='随机光谱条数 (default: 100)')
    p.add_argument('--saveto', default='./mockspectra',
                   help='全部输出目录 (default: ./mockspectra)')
    p.add_argument('--seed', type=int, default=1,
                   help='随机种子，同时用于模板抽取与 SpectrumMaker (default: 1)')
    p.add_argument('--zmin', type=float, default=0.01,
                   help='随机红移下限 (default: 0.01)')
    p.add_argument('--zmax', type=float, default=0.45,
                   help='随机红移上限，BGS 典型范围 (default: 0.45)')
    p.add_argument('--t-exp', type=float, default=900.0, dest='t_exp',
                   help='单次曝光时间 / 秒 (default: 900)')
    p.add_argument('--n-exp', type=int, default=4, dest='n_exp',
                   help='coadd 曝光次数 (default: 4)')
    p.add_argument('--seeing-fwhm', type=float, default=0.8, dest='seeing_fwhm',
                   help='800 nm 处 seeing FWHM / arcsec (default: 0.8)')
    p.add_argument('--nproc', type=int, default=4,
                   help='JUST ETC 与 rrdesi 共用的进程数 (default: 4)')
    return p.parse_args(argv)


def write_runtime(path, records, extra):
    """Write per-step timings (seconds) to ``path``."""
    with open(path, 'w') as f:
        f.write('# quickstart.py runtime\n')
        for key, val in extra:
            f.write('# %s: %s\n' % (key, val))
        for name, dt in records:
            f.write('%s  %.3f\n' % (name, dt))
    print('saved', path)


def main(argv=None):
    args = parse_args(argv)
    saveto = os.path.abspath(args.saveto)
    os.chdir(HERE)
    os.makedirs(saveto, exist_ok=True)

    observed = os.path.join(saveto, 'observed-spectra.fits')
    redrock = os.path.join(saveto, 'redrock.fits')
    details = os.path.join(saveto, 'rrdetails.h5')
    fig_ex = os.path.join(saveto, 'example-spectra.png')
    fig_mag = os.path.join(saveto, 'success_vs_mag.png')
    fig_dz = os.path.join(saveto, 'dz_hist.png')
    runtime_file = os.path.join(saveto, 'runtime.txt')

    host = os.uname()[1]
    t_all = time.perf_counter()
    records = []

    print('=== 1. generate %d mock spectra -> %s ===' % (args.nspec, saveto))
    t0 = time.perf_counter()
    wave, flux, meta, objmeta = generate_mock(
        args.nspec, saveto, args.seed, args.zmin, args.zmax,
    )
    dt = time.perf_counter() - t0
    records.append(('1_generate_mock', dt))
    print('elapsed 1_generate_mock: %.2f s' % dt)

    print('=== 2. convert to observed spectra -> %s ===' % observed)
    t0 = time.perf_counter()
    convert_observed(
        wave, flux, observed,
        t_exp=args.t_exp, n_exp=args.n_exp,
        seeing_fwhm=args.seeing_fwhm, nproc=args.nproc,
    )
    dt = time.perf_counter() - t0
    records.append(('2_convert_observed', dt))
    print('elapsed 2_convert_observed: %.2f s' % dt)

    t0 = time.perf_counter()
    plot_examples(wave, flux, observed, fig_ex)
    dt = time.perf_counter() - t0
    records.append(('2b_plot_examples', dt))
    print('elapsed 2b_plot_examples: %.2f s' % dt)

    print('=== 3. redrock -> %s ===' % redrock)
    t0 = time.perf_counter()
    run_redrock(observed, redrock, details, args.nproc)
    dt = time.perf_counter() - t0
    records.append(('3_redrock', dt))
    print('elapsed 3_redrock: %.2f s' % dt)

    print('=== 4. success rate statistics ===')
    t0 = time.perf_counter()
    meta_file = os.path.join(saveto, 'meta.fits')
    success_stats(redrock, meta_file, fig_mag, fig_dz)
    dt = time.perf_counter() - t0
    records.append(('4_success_stats', dt))
    print('elapsed 4_success_stats: %.2f s' % dt)

    records.append(('total', time.perf_counter() - t_all))
    print('elapsed total: %.2f s' % records[-1][1])
    write_runtime(runtime_file, records, [
        ('host', host),
        ('utc', datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')),
        ('nspec', args.nspec),
        ('nproc', args.nproc),
        ('seed', args.seed),
        ('saveto', saveto),
        ('t_exp', args.t_exp),
        ('n_exp', args.n_exp),
        ('seeing_fwhm', args.seeing_fwhm),
    ])
    print('all outputs in', saveto, sorted(os.listdir(saveto)))
    return 0


if __name__ == '__main__':
    sys.exit(main())
