# Contributing to Wheel-Quadruped Genesis 111

我们非常欢迎您对 Wheel-Quadruped Genesis 111 项目的贡献！无论是修复错误、添加新功能，还是改进文档，您的参与都将使这个项目变得更好。

[English](CONTRIBUTING_en.md) | 中文

## 如何贡献

1. Fork 本仓库
2. 创建您的特性分支 (`git checkout -b feature/AmazingFeature`)
3. 提交您的更改 (`git commit -m '添加一些特性'`)
4. 推送到分支 (`git push origin feature/AmazingFeature`)
5. 开启一个 Pull Request

## 开发流程

1. 确保您已经正确设置了开发环境（参见 README.md）
2. 在进行更改之前创建一个新分支
3. 编写代码时遵循项目的代码规范
4. 为新代码编写测试
5. 确保所有测试都能通过
6. 更新相关文档

## 代码规范

- 使用 [Black](https://github.com/psf/black) 进行 Python 代码格式化
- 遵循 [PEP 8](https://www.python.org/dev/peps/pep-0008/) 风格指南
- 提供详细的注释和文档字符串
- 保持代码简洁和模块化

## Pull Request 指南

1. 确保 PR 描述清楚地说明了更改内容和原因
2. 包含任何必要的文档更新
3. 确保所有自动化测试都通过
4. 如果添加了新功能，请包含适当的测试
5. 遵循现有的代码风格

## 报告问题

如果您发现了 bug 或有新功能建议，请：

1. 检查现有 issues 是否已经报告了该问题
2. 创建一个新的 issue，并包含：
   - 清晰的标题和描述
   - 重现步骤（如果是 bug）
   - 预期行为和实际行为
   - 相关的系统信息和环境细节

## 分支管理

- `main`: 主分支，保持稳定
- `develop`: 开发分支，用于集成新特性
- `feature/*`: 特性分支，用于开发新功能
- `bugfix/*`: 修复分支，用于修复 bug
- `release/*`: 发布分支，用于版本发布准备

## 版本发布流程

1. 从 `develop` 分支创建 `release/*` 分支
2. 在发布分支上进行最终测试和文档更新
3. 合并到 `main` 分支并创建标签
4. 将改动同步回 `develop` 分支

## 行为准则

请参阅我们的 [行为准则](CODE_OF_CONDUCT.md)，了解我们的社区标准。

## 许可证

通过为本项目做出贡献，您同意您的贡献将根据项目的 MIT 许可证进行许可。