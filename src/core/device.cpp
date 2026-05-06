#include "core/device.h"
#include <iostream>
#include <cstdlib>

namespace neuralcpp {

Device::Device(DeviceType type, int device_id)
    : type_(type), device_id_(device_id) {}

Device::~Device() = default;

std::string Device::name() const {
    switch (type_) {
        case DeviceType::CPU: return "CPU";
        case DeviceType::CUDA:
            return "CUDA:" + std::to_string(device_id_);
    }
    return "Unknown";
}

bool Device::operator==(const Device& other) const {
    return type_ == other.type_ && device_id_ == other.device_id_;
}

bool Device::operator!=(const Device& other) const {
    return !(*this == other);
}

bool Device::is_available(DeviceType type) {
    if (type == DeviceType::CPU) return true;
    if (type == DeviceType::CUDA) {
        char* cuda_visible = std::getenv("CUDA_VISIBLE_DEVICES");
        if (!cuda_visible) return true;
        return std::string(cuda_visible).find_first_not_of(" \t\n") != std::string::npos;
    }
    return false;
}

} // namespace neuralcpp
