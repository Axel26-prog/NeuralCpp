#pragma once
#include <cstdint>
#include <memory>
#include <string>
#include <stdexcept>

namespace neuralcpp {

enum class DeviceType { CPU, CUDA };

class Device {
public:
    Device(DeviceType type, int device_id = 0);
    ~Device();

    DeviceType type() const { return type_; }
    int device_id() const { return device_id_; }
    std::string name() const;

    bool operator==(const Device& other) const;
    bool operator!=(const Device& other) const;

    static Device cpu();
    static Device cuda(int device_id = 0);
    static bool is_available(DeviceType type);

private:
    DeviceType type_;
    int device_id_;
};

inline Device Device::cpu() { return Device(DeviceType::CPU, 0); }
inline Device Device::cuda(int device_id) { return Device(DeviceType::CUDA, device_id); }

class DeviceException : public std::runtime_error {
public:
    DeviceException(const std::string& msg) : std::runtime_error(msg) {}
};

} // namespace neuralcpp
