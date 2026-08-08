# SNLO 对标用例（fixtures）

对标 oracle：**SNLO v80**，运行副本在 `C:\SNLO\`（见下方"为什么不在仓库目录里跑"）。

## 为什么不在仓库目录里跑

`newmix.exe` 是 1998 年的 APL+Win 程序，工作目录路径里有空格或非 ASCII 字符时会
**启动后立刻静默退出**（Readme.txt 明说不支持空格；中文同样致命）。
仓库所在路径 `C:\Users\weii2\Desktop\新建文件夹\DiffTHG\SNLO` 含中文，实测秒退。

因此把整个 SNLO 目录复制到 `C:\SNLO\` 运行：

```bash
"C:\SNLO\newmix.exe" SNLO.w3 512m
```

（工作目录必须是 `C:\SNLO`。开始菜单里那个 SNLO 快捷方式指向已不存在的
`C:\Users\weii2\Desktop\laser\SNLO`，是坏的，别用。）

SNLO 的所有输出 `*.DAT` 文件都写在 `C:\SNLO\` 下，用完拷回本目录归档。

## 本目录文件

| 文件 | 对应 SNLO 功能 | 用途 |
|---|---|---|
| `refind_lbo_principal_indices.json` | Ref. Ind. | 主轴折射率 nx/ny/nz @ 1064/532/355 nm，仲裁两套 Sellmeier |
| `qmix_lbo_shg1064_typeI.json` | Qmix | Type I SHG 1064→532 相位匹配角 + d_eff |
| `qmix_lbo_sfg355_typeII.json` | Qmix | Type II SFG 1064+532→355 相位匹配角 + d_eff |
| `pwmixlp_lbo_shg1064.json` | PW-mix-LP | SHG 效率曲线（第 0 步验收 + 第 2 步第一个对标用例） |

骨架里所有 `null` 都是待填的 SNLO 读数。**填之前不要动 `null` 以外的字段**——
那些是输入条件，改了就对不上号了（铁律二：每个数字必须可追溯到一次具体的 SNLO 运行）。
