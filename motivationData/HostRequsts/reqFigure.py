import matplotlib.pyplot as plt
import glob


# Function to process each file and plot data
def process_and_plot(file_path):
    line_numbers = []
    waiting_requests = []

    with open(file_path, 'r') as file:
        lines = file.readlines()

    total_lines = len(lines)

    for index, line in enumerate(lines):
        # Extract the WaitingRequest value from each line
        request_value = int(line.strip().split(': ')[1])
        # Calculate the progress percentage and append to list
        line_numbers.append((index + 1) / total_lines * 100)
        waiting_requests.append(request_value)

    # Create and customize the plot
    plt.figure(figsize=(10, 5))
    plt.plot(line_numbers, waiting_requests, marker='o', markersize=2, linestyle='-', linewidth=1)
    # plt.title(f'WaitingRequest Values for {file_path}')
    plt.xlabel('Program Progress (%)')
    plt.ylabel('Request Accumulation')
    plt.xlim(0, 100)  # Set x-axis limits to range from 0 to 100%
    plt.ylim(bottom=0)
    plt.grid(True)

    # Saving the figure to a PDF file named after the file prefix
    pdf_filename = file_path.split('_')[0] + '.pdf'
    plt.savefig(pdf_filename, format='pdf', bbox_inches='tight')
    plt.close()  # Close the plot to free memory



# Main code block
if __name__ == "__main__":
    # Gather all files matching the pattern from 5_100.txt to 20_100.txt
    file_paths = glob.glob('[5-9]_100.txt') + glob.glob('1[0-9]_100.txt') + glob.glob('20_100.txt')

    # Process and plot data for each file
    for file_path in file_paths:
        process_and_plot(file_path)