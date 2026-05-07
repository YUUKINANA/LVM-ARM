import pefile

dll_path = "./RM_API_C.dll"  # 替换为实际路径
pe = pefile.PE(dll_path)

print("=== 导出函数列表 ===")
for exp in pe.DIRECTORY_ENTRY_EXPORT.symbols:
    if exp.name:
        print(f"0x{exp.address:08x} : {exp.name.decode()}")
    else:
        print(f"0x{exp.address:08x} : [序号 {exp.ordinal}]")
