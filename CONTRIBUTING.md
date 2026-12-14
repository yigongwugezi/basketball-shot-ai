# 贡献和验证

先按首页创建虚拟环境，激活环境后在仓库根目录运行以下命令。测试使用 Python 3.10 和 Node.js 22 或更新版本。

```sh
python -m pip install -r requirements-dev.txt
python -m pytest -q -rs tests reference_v1 benchmarks/reference_v1
node tests/test_ui_model.js
node tests/test_motion_pose.js
node tests/test_coach_agent_eval.js
node shot-analyzer-next/test-model.js
```

专用 WASB 验证集缺失时，对应测试自动跳过。研究工具可能需要单独的第三方代码与依赖。`requirements-product.txt` 用于基础服务，`requirements-dev.txt` 用于回归测试，`requirements.txt` 列出额外数据工具。

## 提交修改

- 说明复现步骤、改动前后的差异和测试结果。避免上传原片、含人脸截图、密钥、个人目录和完整分析响应。
- 修改动作判断时保留对应反例，记录适用机位和观测条件。新增文案应说明画面里的动作、限制和下一步练习。
- 界面修改需检查回放、逐帧、导出和手机宽度。实验界面的 `test-live.cjs` 是带特定样本、研究模型和付费教练的专项集成测试，请仅在具备条件并知悉费用时运行。
- 提交前查看 `git diff --cached`，确认你有权以项目许可发布本次改动。
