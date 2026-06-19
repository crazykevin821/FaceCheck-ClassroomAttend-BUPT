# 贡献指南

感谢你对 FaceCheck-ClassroomAttend-BUPT 的关注！欢迎提交 Bug 报告、功能建议和代码贡献。

## 如何贡献

### 1. Fork 并克隆

```bash
# Fork 本仓库后克隆到本地
git clone https://github.com/你的用户名/FaceCheck-ClassroomAttend-BUPT.git
cd FaceCheck-ClassroomAttend-BUPT
```

### 2. 创建开发分支

```bash
git checkout -b feature/你的功能名
```

### 3. 搭建开发环境

```bash
# 建议使用 Python 3.10 ~ 3.12
python -m venv .venv

# Windows
.venv\Scripts\activate

# macOS / Linux
source .venv/bin/activate

pip install -r requirements.txt
```

### 4. 开发与测试

- 运行系统：`python app.py`
- 确保你的修改不会破坏现有功能
- 如果新增了功能，请在 PR 描述中说明测试方法

### 5. 提交代码

```bash
git add .
git commit -m "feat: 简要描述你的修改"
git push origin feature/你的功能名
```

### 6. 创建 Pull Request

前往 GitHub 仓库页面，点击 **New Pull Request**，选择你的分支，填写描述后提交。

## 代码风格

- 遵循现有代码风格和命名规范
- 变量名和注释使用中文或英文均可，但保持一致性
- UI 相关的颜色常量请使用文件顶部已定义的 iOS 风格色板
- 新增功能请在对应位置添加注释说明

## 提交信息规范

推荐使用以下前缀：

| 前缀 | 说明 |
|------|------|
| `feat:` | 新功能 |
| `fix:` | Bug 修复 |
| `docs:` | 文档更新 |
| `style:` | 代码格式（不影响功能） |
| `refactor:` | 代码重构 |
| `perf:` | 性能优化 |

## 报告 Bug

请使用 [Bug 报告模板](.github/ISSUE_TEMPLATE/bug_report.md) 提交 Issue，并尽量包含：

- 复现步骤
- 期望行为与实际行为
- 操作系统和 Python 版本
- 截图（如果有）

## 许可协议

提交贡献即表示你同意你的代码将以 [MIT License](LICENSE) 发布。
