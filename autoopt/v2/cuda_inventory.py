"""Query the CUDA devices exposed to this process without creating a compute context."""
import ctypes as c
import json
import uuid


def inventory():
    driver = c.CDLL('libcuda.so.1')

    def check(code):
        if code:
            raise RuntimeError(f'CUDA driver error {code}')

    check(driver.cuInit(0))
    count = c.c_int()
    check(driver.cuDeviceGetCount(c.byref(count)))
    rows = []
    for index in range(count.value):
        device = c.c_int()
        check(driver.cuDeviceGet(c.byref(device), index))
        label = c.create_string_buffer(128)
        check(driver.cuDeviceGetName(label, len(label), device))
        total = c.c_size_t()
        check(driver.cuDeviceTotalMem_v2(c.byref(total), device))
        ident = (c.c_ubyte * 16)()
        get_uuid = getattr(driver, 'cuDeviceGetUuid_v2', None) or driver.cuDeviceGetUuid
        uuid_ok = not get_uuid(c.byref(ident), device)
        rows.append({'index': index, 'name': label.value.decode(),
                     'uuid': str(uuid.UUID(bytes=bytes(ident))) if uuid_ok else None,
                     'capacity_mib': total.value // 2**20, 'used_mib': None, 'sm_utilization': None,
                     'inventory_source': 'CUDA Driver API', 'capacity_scope': 'logical device'})
    return rows


if __name__ == '__main__':
    print(json.dumps(inventory()))
