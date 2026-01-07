# Git仓库创建和同步计划

## 1. 任务目标

* 在`\Desktop\pypose`目录创建git仓库

* 同步到GitHub仓库

* 创建并切换到`apollompc`分支

## 2. 执行步骤

### 2.1 初始化本地git仓库

1. **初始化git仓库**

   ```bash
   cd \Desktop\pypose
   git init
   ```

2. **创建.gitignore文件**

   创建适合Python项目的.gitignore文件，包含：
   ```
   # PyPose项目.gitignore
   __pycache__/
   *.pyc
   *.pyo
   *.pyd
   build/
   dist/
   *.egg-info/
   .idea/
   .vscode/
   .DS_Store
   *.log
   *.swp
   *.swo
   *.npz
   *.npy
   checkpoints/
   visualizations/
   ```

3. **添加并提交初始文件**

   ```bash
   git add .
   git commit -m "Initial commit"
   ```

### 2.2 同步到GitHub

1. **创建GitHub仓库**

   * 使用GitHub CLI或网页界面创建新仓库

   * 假设仓库名为`pypose-apollo-mpc`

2. **添加远程仓库**

   ```bash
   git remote add origin https://github.com/<username>/pypose-apollo-mpc.git
   ```

3. **推送主分支**

   ```bash
   git push -u origin master
   ```

### 2.3 创建并切换分支

1. **创建并切换到apollompc分支**

   ```bash
   git checkout -b apollompc
   ```

2. **推送apollompc分支到GitHub**

   ```bash
   git push -u origin apollompc
   ```

## 3. 验证步骤

1. **检查当前分支**

   ```bash
   git branch
   ```

2. **检查远程分支**

   ```bash
   git branch -r
   ```

3. **验证GitHub仓库状态**

   * 登录GitHub查看仓库内容
   * 确认两个分支（master和apollompc）存在
   * 确认所有文件已正确同步

## 4. 预期结果

* 本地git仓库已创建

* 所有文件已提交并同步到GitHub

* 当前工作分支为`apollompc`

* GitHub仓库包含两个分支

## 5. 注意事项

* 确保用户已配置GitHub SSH密钥或HTTPS凭证

* 确保目录权限正确

* 避免提交敏感信息

* 按照最佳实践创建.gitignore文件

