#include <cstddef>
#include <iostream>
#include <vector>

int main() {
    const std::size_t width = 3840;
    const std::size_t height = 2160;
    // blue, green, red: 1 byte each
    const std::size_t channels = 3;
    const double fps = 29.97;

    // Bytes in one raw frame
    const std::size_t frame_bytes = width * height * channels;

    // A std::vector<unsigned char> named frame, holding frame_bytes bytes
    const std::vector<unsigned char> frame(frame_bytes);

    // Megabytes per second of raw video (1 MB = 1e6 bytes)
    const double mb_per_second = (frame_bytes * fps) / 1e6;

    std::cout << "one frame:  " << frame_bytes / 1e6 << " MB\n";
    std::cout << "one second: " << mb_per_second << " MB/s\n";
    return 0;
}