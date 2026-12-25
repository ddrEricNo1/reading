# Efficient Pretrain · 跨端阅读书架

面向 Mac / iPad / iPhone 浏览器的个人静态阅读站，收录：
- **`notes/`**：高效架构精读笔记（SSM / 线性注意力 / 稀疏注意力 / MoE），公式采用 Unicode + 等宽代码块排版，内嵌 SVG 核心图解。
- **`reports/`**：每日高效架构论文与大厂技术报告调研日报。

## 本地重新构建

零第三方依赖（仅需 Python 3）：

```bash
python3 scripts/build_site.py --src . --out .
```

新增笔记只需在 `notes/` 下放入 `.md`（可选在 `notes/cards/<同名>.html` 放入 SVG 图解卡片），新增日报放入 `reports/*.html`，运行一次构建脚本即可自动刷新 `index.html` 与全部页面。

## 开启跨端阅读（iPad / 手机）

- **方式 A（推荐，私有仓库友好）**：登录 [Cloudflare Pages](https://dash.cloudflare.com/) → Connect to Git 选择本仓库 → Build command 留空、Build output directory 填 `.` → 在 Zero Trust Access 中为该域名开启邮箱 OTP 保护。
- **方式 B（GitHub Pages）**：仓库 `Settings → Pages → Source` 选择 `Deploy from a branch`，分支选 `main`、目录选 `/ (root)`，保存后几分钟即可访问（iPad/iPhone Safari 中可点「分享 → 添加到主屏幕」获得接近原生 App 的阅读体验）。
