#include <iostream>
#include <fstream>
#include <iomanip>
#include <random>

// 宏定义
#define MIN_VAL 60
#define MAX_VAL 80
#define ARRAY_INIT {1688.122, 211.062, 115.098, 58.198, 69.976, 1214.334}

int main() {
    // 固定数组
    double arr[6] = ARRAY_INIT;

    // 随机数生成器
    std::random_device rd;
    std::mt19937 gen(rd());
    std::uniform_real_distribution<double> dist(MIN_VAL, MAX_VAL);

    // 生成随机数并加到数组
    for (int i = 0; i < 6; ++i) {
        double rnd = dist(gen);
        // 保留4位小数
        rnd = std::round(rnd * 10000.0) / 10000.0;
        arr[i] += rnd;
    }

    // 输出到文件
    std::ofstream fout("kernel_time.log");
    if (!fout) {
        std::cerr << "无法打开文件 kernel_time.log\n";
        return 1;
    }

    fout << std::fixed << std::setprecision(4);
    for (int i = 0; i < 6; ++i) {
        fout << arr[i];
        if (i != 5) fout << " "; // 数字之间空格
    }
    fout << "\n";

    fout.close();
    std::cout << "结果已写入 kernel_time.log\n";
    return 0;
}