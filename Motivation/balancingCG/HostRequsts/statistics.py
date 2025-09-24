def read_stats(filename):
    total = 0
    count = 0
    max_value = float('-inf')  # 初始化为负无穷大

    try:
        with open(filename, 'r') as file:
            for line in file:
                if "WaitingRequest:" in line:
                    parts = line.split()
                    if len(parts) == 2 and parts[0] == "WaitingRequest:":
                        try:
                            number = int(parts[1])
                            total += number
                            count += 1
                            if number > max_value:
                                max_value = number  # 更新最大值
                        except ValueError:
                            print(f"Warning: Invalid line format or number in {filename}. Skipping line.")
    except FileNotFoundError:
        print(f"Error: The file {filename} does not exist.")
        return None, None

    if count > 0:
        average = total / count
        return average, max_value
    else:
        print(f"No valid WaitingRequest entries found in {filename}.")
        return None, None


def process_files(start, end, suffix):
    averages = []
    max_values = []
    for i in range(start, end + 1):
        filename = f"{i}_{suffix}.txt"
        avg, max_val = read_stats(filename)
        if avg is not None:
            averages.append(avg)
            max_values.append(max_val)
            print(f"Average WaitingRequest for {filename}: {avg:.2f}")
            print(f"Maximum WaitingRequest for {filename}: {max_val}")
    return averages, max_values


# 调用函数，处理文件从5_100.txt到20_100.txt
averages, max_values = process_files(5, 20, "100")

print("Averages:", averages)
print("Maximum values:", max_values)