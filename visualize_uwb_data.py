#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
UWBデータ可視化プログラム
CSVファイルからUWB測定データを読み込み、グラフを生成します。
"""

from typing import Optional, cast, List

import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from matplotlib.collections import LineCollection
from matplotlib.colors import Normalize
from numpy.typing import ArrayLike
import matplotlib
import numpy as np
import sys
import os
from pathlib import Path

# 日本語フォント設定
def setup_japanese_font():
    """日本語フォントを設定する"""
    # macOS用の日本語フォント設定
    if sys.platform == 'darwin':
        matplotlib.rcParams['font.family'] = 'Hiragino Sans'
    # Windows用
    elif sys.platform == 'win32':
        matplotlib.rcParams['font.family'] = 'MS Gothic'
    # Linux用
    else:
        matplotlib.rcParams['font.family'] = 'IPAGothic'

    # マイナス記号の文字化け対策
    matplotlib.rcParams['axes.unicode_minus'] = False


def load_csv_data(file_path: str) -> pd.DataFrame:
    """
    CSVファイルからデータを読み込む

    Args:
        file_path: CSVファイルのパス

    Returns:
        pandas DataFrame
    """
    df = pd.read_csv(file_path)
    return df


def convert_time_to_seconds(df: pd.DataFrame) -> pd.DataFrame:
    """
    タイムスタンプを開始時点からの経過秒数に変換する

    Args:
        df: データフレーム

    Returns:
        経過秒数列を追加したデータフレーム
    """
    df = df.copy()
    start_time = df['time'].iloc[0]
    df['elapsed_seconds'] = (df['time'] - start_time) / 1000.0  # ミリ秒から秒に変換
    return df


def plot_distance(df: pd.DataFrame, ax: Axes) -> None:
    """
    距離の時系列グラフを描画する

    Args:
        df: データフレーム
        ax: matplotlib Axes オブジェクト
    """
    ax.plot(df['elapsed_seconds'], df['distance'], 'b-', linewidth=1, label='距離')
    ax.set_xlabel('経過時間 (秒)')
    ax.set_ylabel('距離 (cm)')
    ax.set_title('距離の時系列変化')
    ax.grid(True, alpha=0.3)
    ax.legend()


def plot_azimuth_elevation(df: pd.DataFrame, ax: Axes) -> None:
    """
    方位角と仰角の時系列グラフを描画する

    Args:
        df: データフレーム
        ax: matplotlib Axes オブジェクト
    """
    ax.plot(df['elapsed_seconds'], df['azimuth'], 'r-', linewidth=1, label='方位角 (Azimuth)')
    ax.plot(df['elapsed_seconds'], df['elevation'], 'g-', linewidth=1, label='仰角 (Elevation)')
    ax.set_xlabel('経過時間 (秒)')
    ax.set_ylabel('角度 (度)')
    ax.set_title('方位角・仰角の時系列変化')
    ax.grid(True, alpha=0.3)
    ax.legend()


def plot_nlos_status(df: pd.DataFrame, ax: Axes) -> None:
    """
    NLOS状態の時系列グラフを描画する

    Args:
        df: データフレーム
        ax: matplotlib Axes オブジェクト
    """
    colors = ['green' if x == 0 else 'red' for x in df['nLos']]
    ax.scatter(df['elapsed_seconds'], df['nLos'], c=colors, s=10, alpha=0.7)
    ax.set_xlabel('経過時間 (秒)')
    ax.set_ylabel('NLOS状態')
    ax.set_title('NLOS状態 (0: LOS, 1: NLOS)')
    ax.set_yticks([0, 1])
    ax.set_yticklabels(['LOS (見通し良)', 'NLOS (見通し悪)'])
    ax.grid(True, alpha=0.3)


def plot_pdoa(df: pd.DataFrame, ax: Axes) -> None:
    """
    PDoA値の時系列グラフを描画する

    Args:
        df: データフレーム
        ax: matplotlib Axes オブジェクト
    """
    ax.plot(df['elapsed_seconds'], df['pDoA1'], 'c-', linewidth=1, label='pDoA1')
    ax.plot(df['elapsed_seconds'], df['pDoA2'], 'm-', linewidth=1, label='pDoA2')
    ax.set_xlabel('経過時間 (秒)')
    ax.set_ylabel('PDoA値')
    ax.set_title('PDoA値の時系列変化')
    ax.grid(True, alpha=0.3)
    ax.legend()

def smooth_data(data: np.ndarray, window_size: int = 5) -> np.ndarray:
    """
    移動平均フィルターでデータを平滑化する

    Args:
        data: 入力データ
        window_size: 平滑化ウィンドウサイズ

    Returns:
        平滑化されたデータ
    """
    kernel = np.ones(window_size) / window_size
    # 'same'モードで元のデータと同じ長さを維持
    smoothed = np.convolve(data, kernel, mode='same')
    return smoothed


def convert_to_xy(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """
    極座標からXY座標に変換する

    Args:
        df: データフレーム

    Returns:
        (x座標配列, y座標配列)のタプル
    """
    azimuth_rad = np.radians(df['azimuth'])
    x = df['distance'] * np.sin(azimuth_rad)
    y = df['distance'] * np.cos(azimuth_rad)
    return np.asarray(x.values), np.asarray(y.values)


def plot_nlos_points(
    x_arr: np.ndarray,
    y_arr: np.ndarray,
    nlos: np.ndarray,
    ax: Axes
) -> None:
    """
    NLOS（見通し悪）の位置に赤い点をプロットする

    Args:
        x_arr: X座標の配列
        y_arr: Y座標の配列
        nlos: NLOS状態の配列（1=NLOS, 0=LOS）
        ax: matplotlib Axes オブジェクト
    """
    # NLOSの位置を抽出
    nlos_mask = nlos == 1
    x_nlos = x_arr[nlos_mask]
    y_nlos = y_arr[nlos_mask]

    # NLOSの位置に赤い点をプロット
    if len(x_nlos) > 0:
        ax.scatter(x_nlos, y_nlos, c='red', s=50, marker='x',
                   label='NLOS', zorder=4, linewidths=2)


def plot_xy_trajectory(
    x_arr: np.ndarray,
    y_arr: np.ndarray,
    elapsed: np.ndarray,
    ax: Axes,
    nlos: Optional[np.ndarray] = None
) -> None:
    """
    XY平面での軌跡を描画する

    Args:
        x_arr: X座標の配列
        y_arr: Y座標の配列
        elapsed: 経過時間の配列
        ax: matplotlib Axes オブジェクト
        nlos: NLOS状態の配列（オプション）
    """
    points = np.array([x_arr, y_arr]).T.reshape(-1, 1, 2)
    segments = np.concatenate([points[:-1], points[1:]], axis=1)

    # 各セグメントの色を時間で決定（最後の1点を除く）
    elapsed_seg = elapsed[:-1]
    norm = Normalize(float(elapsed_seg.min()), float(elapsed_seg.max()))
    segments_list = cast(List[ArrayLike], segments.tolist())
    lc = LineCollection(segments_list, cmap='jet', norm=norm)
    lc.set_array(elapsed_seg)
    lc.set_linewidth(2)
    line = ax.add_collection(lc)

    # NLOSの位置に赤い点をプロット
    if nlos is not None:
        plot_nlos_points(x_arr, y_arr, nlos, ax)

    # 開始点と終了点をマーク（平滑化後の座標を使用）
    ax.scatter(x_arr[0], y_arr[0], c='green', s=150, marker='o',
               label='開始', zorder=5, edgecolors='black')
    ax.scatter(x_arr[-1], y_arr[-1], c='red', s=150, marker='s',
               label='終了', zorder=5, edgecolors='black')

    # 軸の範囲を正方形に調整
    ax.autoscale()
    x_min, x_max = ax.get_xlim()
    y_min, y_max = ax.get_ylim()

    # X軸とY軸の範囲を同じにする（大きい方に合わせる）
    x_range = x_max - x_min
    y_range = y_max - y_min
    max_range = max(x_range, y_range)

    # 中心を計算して、同じ範囲で設定
    x_center = (x_max + x_min) / 2
    y_center = (y_max + y_min) / 2
    ax.set_xlim(x_center - max_range / 2, x_center + max_range / 2)
    ax.set_ylim(y_center - max_range / 2, y_center + max_range / 2)

    ax.set_xlabel('X座標 (cm)')
    ax.set_ylabel('Y座標 (cm)')
    ax.set_title('XY平面での軌跡')
    ax.grid(True, alpha=0.3)
    ax.legend()
    ax.set_aspect('equal', adjustable='box')

    plt.colorbar(line, ax=ax, label='経過時間 (秒)')


def create_summary_statistics(df: pd.DataFrame) -> dict:
    """
    データの統計サマリーを作成する

    Args:
        df: データフレーム

    Returns:
        統計情報の辞書
    """
    stats = {
        '総データポイント数': len(df),
        '測定時間 (秒)': df['elapsed_seconds'].max(),
        '距離 - 平均 (cm)': df['distance'].mean(),
        '距離 - 最小 (cm)': df['distance'].min(),
        '距離 - 最大 (cm)': df['distance'].max(),
        '距離 - 標準偏差 (cm)': df['distance'].std(),
        '方位角 - 平均 (度)': df['azimuth'].mean(),
        '方位角 - 範囲 (度)': df['azimuth'].max() - df['azimuth'].min(),
        'NLOS発生率 (%)': (df['nLos'].sum() / len(df)) * 100,
    }
    return stats


def print_statistics(stats: dict) -> None:
    """
    統計情報を表示する

    Args:
        stats: 統計情報の辞書
    """
    print("\n" + "=" * 50)
    print("📊 データ統計サマリー")
    print("=" * 50)
    for key, value in stats.items():
        if isinstance(value, float):
            print(f"  {key}: {value:.2f}")
        else:
            print(f"  {key}: {value}")
    print("=" * 50 + "\n")


def create_timeseries_plots(df: pd.DataFrame, output_dir: Optional[str] = None) -> None:
    """
    時系列グラフを作成して保存する

    Args:
        df: データフレーム
        output_dir: 出力ディレクトリ（Noneの場合は表示のみ）
    """
    fig1, axes1 = plt.subplots(2, 2, figsize=(14, 10))
    fig1.suptitle('UWB測定データ - 時系列分析', fontsize=14, fontweight='bold')

    plot_distance(df, axes1[0, 0])
    plot_azimuth_elevation(df, axes1[0, 1])
    plot_nlos_status(df, axes1[1, 0])
    plot_pdoa(df, axes1[1, 1])

    plt.tight_layout()

    if output_dir:
        fig1.savefig(os.path.join(output_dir, 'uwb_timeseries.png'), dpi=150, bbox_inches='tight')
        print(f"✅ 時系列グラフを保存しました: {os.path.join(output_dir, 'uwb_timeseries.png')}")


def create_position_plot(
    x_arr: np.ndarray,
    y_arr: np.ndarray,
    elapsed: np.ndarray,
    output_dir: Optional[str] = None,
    filename: str = 'uwb_position.png'
) -> None:
    """
    位置グラフを作成して保存する

    Args:
        x_arr: X座標の配列
        y_arr: Y座標の配列
        elapsed: 経過時間の配列
        output_dir: 出力ディレクトリ（Noneの場合は表示のみ）
        filename: 出力ファイル名
    """
    fig = plt.figure(figsize=(10, 8))

    ax_xy = fig.add_subplot(1, 1, 1)
    plot_xy_trajectory(x_arr, y_arr, elapsed, ax_xy)

    fig.suptitle('UWB測定データ - 位置分析', fontsize=14, fontweight='bold')
    plt.tight_layout()

    if output_dir:
        filepath = os.path.join(output_dir, filename)
        fig.savefig(filepath, dpi=150, bbox_inches='tight')
        print(f"✅ 位置グラフを保存しました: {filepath}")


def create_position_plot_with_nlos(
    x_arr: np.ndarray,
    y_arr: np.ndarray,
    elapsed: np.ndarray,
    nlos: np.ndarray,
    output_dir: Optional[str] = None,
    filename: str = 'uwb_position_nlos.png'
) -> None:
    """
    NLOSマーカー付きの位置グラフを作成して保存する

    Args:
        x_arr: X座標の配列
        y_arr: Y座標の配列
        elapsed: 経過時間の配列
        nlos: NLOS状態の配列（1=NLOS, 0=LOS）
        output_dir: 出力ディレクトリ（Noneの場合は表示のみ）
        filename: 出力ファイル名
    """
    fig = plt.figure(figsize=(10, 8))

    ax_xy = fig.add_subplot(1, 1, 1)
    plot_xy_trajectory(x_arr, y_arr, elapsed, ax_xy, nlos)

    fig.suptitle('UWB測定データ - 位置分析 (NLOS表示)', fontsize=14, fontweight='bold')
    plt.tight_layout()

    if output_dir:
        filepath = os.path.join(output_dir, filename)
        fig.savefig(filepath, dpi=150, bbox_inches='tight')
        print(f"✅ 位置グラフ(NLOS付き)を保存しました: {filepath}")


def find_csv_files(directory: str) -> list:
    """
    指定ディレクトリ内のCSVファイルを検索する

    Args:
        directory: 検索するディレクトリ

    Returns:
        CSVファイルパスのリスト
    """
    csv_files = list(Path(directory).glob('*.csv'))
    return [str(f) for f in csv_files]


def main():
    """メイン関数"""
    # 日本語フォント設定
    setup_japanese_font()

    # スクリプトのディレクトリを取得
    script_dir = os.path.dirname(os.path.abspath(__file__))

    # ========================================
    # CSVファイル名を指定
    # ========================================
    csv_filename = '2025-11-28-14-36-09机一周2.csv'
    csv_file = os.path.join(script_dir, csv_filename)

    # ファイルの存在確認
    if not os.path.exists(csv_file):
        print(f"❌ CSVファイルが見つかりませんでした: {csv_filename}")
        return

    print(f"📂 読み込み中: {csv_filename}")

    # データ読み込み
    df = load_csv_data(csv_file)

    # 経過時間を追加
    df = convert_time_to_seconds(df)

    # 統計情報を表示
    stats = create_summary_statistics(df)
    print_statistics(stats)

    # XY座標に変換
    x_raw, y_raw = convert_to_xy(df)

    # 平滑化フィルターを適用
    window_size = 5
    x_smooth = smooth_data(x_raw, window_size)
    y_smooth = smooth_data(y_raw, window_size)

    # 経過時間とNLOS状態を取得
    elapsed = np.asarray(df['elapsed_seconds'].values)
    nlos = np.asarray(df['nLos'].values)

    # 時系列グラフを作成・保存
    # create_timeseries_plots(df, output_dir=script_dir)

    # 位置グラフを作成・保存
    create_position_plot(x_raw, y_raw, elapsed, output_dir=script_dir,
                         filename='uwb_position_raw.png')
    create_position_plot(x_smooth, y_smooth, elapsed, output_dir=script_dir,
                         filename='uwb_position_smooth.png')

    # NLOSマーカー付き位置グラフを作成・保存
    create_position_plot_with_nlos(x_raw, y_raw, elapsed, nlos, output_dir=script_dir,
                                   filename='uwb_position_raw_nlos.png')
    create_position_plot_with_nlos(x_smooth, y_smooth, elapsed, nlos, output_dir=script_dir,
                                   filename='uwb_position_smooth_nlos.png')

    # グラフを表示
    plt.show()

    print("✅ 処理が完了しました。")


if __name__ == '__main__':
    main()
