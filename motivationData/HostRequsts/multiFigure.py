
import matplotlib
matplotlib.rcParams['font.family'] = 'Times New Roman'   # 设置字体为 Times New Roman
matplotlib.rcParams['pdf.fonttype'] = 42                 # PDF 强制嵌入 TrueType 字体
matplotlib.rcParams['ps.fonttype'] = 42                  # PS 也使用 TrueType 字体
import matplotlib.pyplot as plt
plt.rcParams.update({'font.size': 15})
# Define filenames and their corresponding subplot titles
file_info = [
    ('9_100.txt', '(a) $2^9$ Threads'),
    ('11_100.txt', '(b) $2^{11}$ Threads'),
    ('16_100.txt', '(c) $2^{16}$ Threads'),
    ('17_100.txt', '(d) $2^{17}$ Threads'),
    ('18_100.txt', '(e) $2^{18}$ Threads'),
    ('20_100.txt', '(f) $2^{20}$ Threads'),
]

# Create a figure with 3 rows and 2 columns of subplots
fig, axs = plt.subplots(3, 2, figsize=(12, 12))
axs = axs.flatten()

# Process each file and plot in the corresponding subplot

for idx, (filename, title) in enumerate(file_info):
    line_numbers = []
    waiting_requests = []

    try:
        with open(f"./{filename}", 'r') as file:
            lines = file.readlines()

        total_lines = len(lines)

        for index, line in enumerate(lines):
            request_value = int(line.strip().split(': ')[1])
            line_numbers.append((index + 1) / total_lines * 100)
            waiting_requests.append(request_value)

        ax = axs[idx]
        ax.plot(line_numbers, waiting_requests, marker='o', markersize=0.5, linestyle='-', linewidth=1)
        ax.set_xlabel('Program Progress (%)', fontsize=12)
        ax.set_ylabel('Request Accumulation', fontsize=12)
        ax.set_xlim(0, 100)
        ax.set_ylim(bottom=0)
        ax.grid(True)

        # 将标题显示在图下方
        ax.text(0.5, -0.18, title, transform=ax.transAxes,
                fontsize=12, ha='center', va='top')

    except FileNotFoundError:
        axs[idx].text(0.5, 0.5, f"{filename} not found", ha='center', va='center')
        axs[idx].set_title(title)

# Adjust layout and save the combined plot
plt.tight_layout()
output_path = "./combined_subplots.pdf"
plt.savefig(output_path, format='pdf', bbox_inches='tight')
plt.close()
