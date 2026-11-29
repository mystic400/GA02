# plot the training curves of the v17.1 model, PyTorch run compared with
# the original TensorFlow run, saves images/model_logs_v17.1.png
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd

version = 'v17.1'
window = 20 # moving average window (in log points, 1 log point = 500 iterations)

runs = [('PyTorch', 'model_logs/{:s}.csv'.format(version), '#2a78d6'),
        ('TensorFlow (original)', 'model_logs/{:s}_tensorflow.csv'.format(version), '#eb6834')]
ink, muted, grid = '#0b0b0b', '#898781', '#e1e0d9'

fig, axs = plt.subplots(2, 1, figsize=(9, 7.5), sharex=True,
                        gridspec_kw={'height_ratios': [3, 2]})
fig.patch.set_facecolor('#fcfcfb')
end_labels = []
for name, path, color in runs:
    df = pd.read_csv(path)
    df['loss'] = pd.to_numeric(df['loss'], errors='coerce')
    x = df['iteration']
    length_ma = df['length_mean'].rolling(window, min_periods=1).mean()
    loss_ma = df['loss'].rolling(window, min_periods=1).mean()
    # raw evaluation values are noisy (8 games), keep them faint
    axs[0].plot(x, df['length_mean'], color=color, alpha=0.18, linewidth=1)
    axs[0].plot(x, length_ma, color=color, linewidth=2, label=name)
    end_labels.append([name, x.iloc[-1], length_ma.iloc[-1]])
    axs[1].plot(x, loss_ma, color=color, linewidth=2, label=name)

# direct labels at the line ends, pushed apart if they would overlap
end_labels.sort(key=lambda l: l[2])
for i in range(1, len(end_labels)):
    end_labels[i].append(max(end_labels[i][2], end_labels[i-1][-1] + 1.4))
end_labels[0].append(end_labels[0][2])
for name, x_end, y_end, y_text in end_labels:
    axs[0].annotate('{:s}  {:.1f}'.format(name, y_end), (x_end, y_end),
                    xytext=(x_end*1.015, y_text), va='center', fontsize=9, color=ink)
axs[0].set_title('Snake v17.1: mean length of the greedy agent during training',
                 loc='left', fontsize=12, color=ink)
axs[0].set_ylabel('Mean snake length\n({:d}-point moving average)'.format(window))
axs[1].set_ylabel('Huber loss\n(moving average)')
axs[1].set_xlabel('Training iteration')
axs[0].legend(loc='upper left', frameon=False)
for ax in axs:
    ax.set_facecolor('#fcfcfb')
    ax.grid(axis='y', color=grid, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ['top', 'right']:
        ax.spines[side].set_visible(False)
    for side in ['left', 'bottom']:
        ax.spines[side].set_color(muted)
    ax.tick_params(colors=muted)
    ax.yaxis.label.set_color(ink)
    ax.xaxis.label.set_color(ink)
axs[0].set_ylim(bottom=0)
axs[1].set_ylim(bottom=0)
# leave room on the right for the end labels, ticks only over the data
x_max = max(l[1] for l in end_labels)
axs[0].set_xlim(0, x_max*1.3)
ticks = [v for v in range(0, int(x_max)+1, 50000)]
axs[1].set_xticks(ticks)
axs[1].set_xticklabels(['{:d}k'.format(v//1000) if v else '0' for v in ticks])
plt.tight_layout()
fig.savefig('images/model_logs_{:s}.png'.format(version), dpi=110)
print('saved images/model_logs_{:s}.png'.format(version))
