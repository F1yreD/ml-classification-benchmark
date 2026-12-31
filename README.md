# ml-classification-benchmark
![Downloads](https://img.shields.io/github/downloads/F1yreD/ml-classification-benchmark/total)
![Visitors](https://visitor-badge.laobi.icu/badge?page_id=F1yreD.ml-classification-benchmark)
![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?logo=scikitlearn&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)
![Transformers](https://img.shields.io/badge/Transformers-FFD21E?logo=huggingface&logoColor=black)
![Jupyter](https://img.shields.io/badge/Jupyter-F37626?logo=jupyter&logoColor=white)

<img src="./thumb.jpeg" width="110" align="right" alt="仓库封面"/>

这里记录了我从 Python 基础到大语言模型的学习过程。前半部分用小练习熟悉语法、数据处理和传统机器学习，后半部分用 PyTorch 实现图像分类、文本生成和 BERT 微调。

[学习路线](#学习路线) · [重点实验](#重点实验) · [快速开始](#快速开始) · [训练工具](#训练工具) · [文件索引](#文件索引)

## 学习路线

| 章节 | 主题 | 学习内容 |
| --- | --- | --- |
| 01–05 | Python 基础 | 数据结构、函数、面向对象、异常处理与模块 |
| 06–08 | 文件与算法 | 文件操作、正则表达式、二叉树、排序、Matplotlib |
| 09–10 | 数据分析 | NumPy 数组与轴、Pandas 数据表 |
| 11–14 | 机器学习 | 特征工程、KNN、网格搜索、朴素贝叶斯、树模型、回归与聚类 |
| 15–18 | PyTorch 基础 | 张量、Dataset、DataLoader、训练循环、BatchNorm 与 Dropout |
| 19–22 | 神经网络与计算机视觉 | Wide & Deep、自定义层与损失函数、卷积、数据增强与迁移学习 |
| 23–25 | 自然语言处理 | 词嵌入、序列填充、RNN、LSTM、子词编码与文本生成 |
| 26 | 大语言模型 | BERT 参数高效微调、ChatGLM、GLM-4V、相对位置编码与 RoPE |
| 27 | 大语言模型推理、微调与架构 | ChatGLM3 命令行推理、BERT 参数高效微调、DeepSeek-V3 的多头潜在注意力（MLA）与混合专家（MoE） |
| 28 | GLM-4 聊天应用与 DeepSeek-V3 推理 | 法律问答数据预处理、GLM-4-9B 与 LoRA 模型的流式对话、DeepSeek-V3 推理 |
| 29 | DeepSeek-R1 微调、RAG 与 CLIP | 使用 Unsloth 微调并评估 DeepSeek-R1 系列模型、检索增强生成、CLIP 图文匹配 |

## 重点实验

| 任务 | 实验入口 | 观察重点 |
| --- | --- | --- |
| 新闻分类 | [朴素贝叶斯](13_bayes_tree_linear_regression/1-朴素贝叶斯实现新闻分类.ipynb) | 如何将新闻文本转换为分类器的输入特征 |
| CIFAR-10 图像分类 | [VGG](21_vgg_cifar10/02_cifar10_vgg.ipynb) · [ResNet](22_resnet_inception_vgg/04_cifar10_resnet.ipynb) · [Inception](22_resnet_inception_vgg/05_cifar10_inceptionNet.ipynb) | 对照 [VGG11 结构图](21_vgg_cifar10/vgg11_structure.png) 和 [ResNet18 结构图](22_resnet_inception_vgg/resnet18_structure.png)，查看残差连接如何改变特征传递路径 |
| IMDB 情感分类 | [LSTM](25_lstm_text_generation_subword/04_embedding_lstm.ipynb) · [子词编码](25_lstm_text_generation_subword/06_embedding_lstm_subword.ipynb) | 比较不同编码方式下的输入序列 |
| 莎士比亚文本生成 | [RNN](24_rnn_text_generation/03_text_generation.ipynb) · [LSTM](25_lstm_text_generation_subword/05_text_generation_lstm.ipynb) | 调整采样温度，观察文本的重复程度和多样性 |
| 注意力与位置编码 | [相对位置编码与 RoPE](26_llm_peft_glm_rope/相对位置编码与旋转位置编码.ipynb) | 追踪位置差如何影响查询向量和键向量的点积 |

### BERT 微调需要更新多少参数？

[第 26 章 PEFT 实验](26_llm_peft_glm_rope/PEFT（Parameter_Efficient_Fine_Tuning_讲解%29.ipynb) 使用 SST-2 做情感二分类。下表取自笔记本保存的输出，占比以各方案的模型总参数量为分母。K 表示千，M 表示百万。

| 训练方案 | 可训练参数量 | 占比 |
| --- | ---: | ---: |
| 冻结 BERT，仅训练分类头 | 769 | <0.01% |
| BitFit | 103.68K | 0.09% |
| LoRA（rank=8，alpha=32） | 295.68K | 0.27% |
| P-Tuning | 1.79M | 1.61% |
| Adapter（adapter_size=64） | 2.38M | 2.13% |
| Prefix Tuning | 14.78M | 11.89% |
| P-Tuning v2 | 14.78M | 11.89% |
| 全参数微调 | 109.48M | 100% |

只训练分类头时，768 维的 BERT 表示映射到一个输出，需要 768 个权重和 1 个偏置。比较分类效果还需查看验证集指标。

## 训练工具

根目录的 [trainmodule.py](trainmodule.py) 提供以下组件。导入前请安装 TensorBoard，并确保 Python 模块搜索路径包含仓库根目录。

| 组件 | 用途 |
| --- | --- |
| `Trainer` | 训练和评估多分类、二分类及回归模型，绘制训练曲线 |
| `EarlyStopping` | 根据指标变化和耐心轮数判断是否提前停止 |
| `ModelCheckpoint` | 按监控指标保存模型权重 |
| `TensorBoardCallback` | 记录模型图、损失、准确率和学习率 |

## 文件索引

按章节展开查看脚本和笔记本。`_test` 目录包含对应章节的练习与实验变体。

<details>
<summary>01–05 · Python 基础</summary>

- [01_basic](01_basic/)
  - [1-Hello_world.py](01_basic/1-Hello_world.py)
  - [2-变量.py](01_basic/2-变量.py)
  - [3-非数字类型.py](01_basic/3-非数字类型.py)
  - [4-整数.py](01_basic/4-整数.py)
  - [5-浮点数精度.py](01_basic/5-浮点数精度.py)
  - [6-输出.py](01_basic/6-输出.py)
  - [7-输入.py](01_basic/7-输入.py)
  - [8-运算符.py](01_basic/8-运算符.py)
  - [9-选择.py](01_basic/9-选择.py)
  - [10-循环.py](01_basic/10-循环.py)
- [02_ data_structure](02_%20data_structure/)
  - [1-选择循环题目练习.py](02_%20data_structure/1-选择循环题目练习.py)
  - [2-字符串.py](02_%20data_structure/2-字符串.py)
  - [3-列表.py](02_%20data_structure/3-列表.py)
  - [4-元组.py](02_%20data_structure/4-元组.py)
  - [5-字典.py](02_%20data_structure/5-字典.py)
  - [6-集合.py](02_%20data_structure/6-集合.py)
  - [7-学习地址.py](02_%20data_structure/7-学习地址.py)
  - [8-公共方法.py](02_%20data_structure/8-公共方法.py)
  - [9-推导式.py](02_%20data_structure/9-推导式.py)
  - [10-test.py](02_%20data_structure/10-test.py)
- [03_function](03_function/)
  - [1-函数基础.py](03_function/1-函数基础.py)
  - [2-函数嵌套.py](03_function/2-函数嵌套.py)
  - [3-局部变量与全局变量.py](03_function/3-局部变量与全局变量.py)
  - [4-把函数做为参数传递.py](03_function/4-把函数做为参数传递.py)
  - [5-函数进阶.py](03_function/5-函数进阶.py)
  - [6-不定长参数.py](03_function/6-不定长参数.py)
  - [7-拆包.py](03_function/7-拆包.py)
  - [8-引用.py](03_function/8-引用.py)
  - [9-匿名函数.py](03_function/9-匿名函数.py)
  - [10-递归.py](03_function/10-递归.py)
  - [11-Python的内存管理.py](03_function/11-Python的内存管理.py)
  - [12-类与对象.py](03_function/12-类与对象.py)
  - [13-内置方法.py](03_function/13-内置方法.py)
- [04_class](04_class/)
  - [1-摆放家具.py](04_class/1-摆放家具.py)
  - [2-封装案例1.py](04_class/2-封装案例1.py)
  - [3-封装案例2.py](04_class/3-封装案例2.py)
  - [4-读写分离.py](04_class/4-读写分离.py)
  - [5-私有方法.py](04_class/5-私有方法.py)
  - [6-继承.py](04_class/6-继承.py)
  - [7-继承初始化带参数.py](04_class/7-继承初始化带参数.py)
  - [8-多继承.py](04_class/8-多继承.py)
  - [9-多继承的方法查找问题.py](04_class/9-多继承的方法查找问题.py)
  - [10-子类调用父类中的方法.py](04_class/10-子类调用父类中的方法.py)
- [05_oop_advanced_exception_module](05_oop_advanced_exception_module/)
  - [1-对象方法中使用super.py](05_oop_advanced_exception_module/1-对象方法中使用super.py)
  - [2-子类中是否可以使用父类的私有属性.py](05_oop_advanced_exception_module/2-子类中是否可以使用父类的私有属性.py)
  - [3-多态.py](05_oop_advanced_exception_module/3-多态.py)
  - [4-类属性.py](05_oop_advanced_exception_module/4-类属性.py)
  - [5-类方法与静态方法.py](05_oop_advanced_exception_module/5-类方法与静态方法.py)
  - [6-单例模式.py](05_oop_advanced_exception_module/6-单例模式.py)
  - [7-练习身份运算符.py](05_oop_advanced_exception_module/7-练习身份运算符.py)
  - [8-捕获不同类型异常.py](05_oop_advanced_exception_module/8-捕获不同类型异常.py)
  - [9-得到异常发生在哪一行.py](05_oop_advanced_exception_module/9-得到异常发生在哪一行.py)
  - [10-异常发生在具体的模块-函数-行.py](05_oop_advanced_exception_module/10-异常发生在具体的模块-函数-行.py)
  - [11-异常的传递.py](05_oop_advanced_exception_module/11-异常的传递.py)
  - [12-抛出异常.py](05_oop_advanced_exception_module/12-抛出异常.py)
  - [13-断言异常.py](05_oop_advanced_exception_module/13-断言异常.py)
  - [14-自定义类型异常.py](05_oop_advanced_exception_module/14-自定义类型异常.py)
  - [15-使用模块.py](05_oop_advanced_exception_module/15-使用模块.py)
  - [16-理解模块属性.py](05_oop_advanced_exception_module/16-理解模块属性.py)
  - [17-使用包.py](05_oop_advanced_exception_module/17-使用包.py)
  - [18-使用包2.py](05_oop_advanced_exception_module/18-使用包2.py)
  - [19-使用第三方的包或者模块.py](05_oop_advanced_exception_module/19-使用第三方的包或者模块.py)
  - [20-文件操作.py](05_oop_advanced_exception_module/20-文件操作.py)
  - [calc.py](05_oop_advanced_exception_module/calc.py)
  - [calc1_longlong.py](05_oop_advanced_exception_module/calc1_longlong.py)
  - [calc2.py](05_oop_advanced_exception_module/calc2.py)
  - [file.txt](05_oop_advanced_exception_module/file.txt)
  - [my_module.py](05_oop_advanced_exception_module/my_module.py)
  - [dir](05_oop_advanced_exception_module/dir/)
  - [my_package](05_oop_advanced_exception_module/my_package/)
    - [`__init__.py`](05_oop_advanced_exception_module/my_package/__init__.py)
    - [my_module1.py](05_oop_advanced_exception_module/my_package/my_module1.py)
    - [my_module2.py](05_oop_advanced_exception_module/my_package/my_module2.py)

</details>

<details>
<summary>06–08 · 文件与算法</summary>

- [06_file_copy_regex](06_file_copy_regex/)
  - [1-文件操作.py](06_file_copy_regex/1-文件操作.py)
  - [2-文件操作函数.py](06_file_copy_regex/2-文件操作函数.py)
  - [3-使用with.py](06_file_copy_regex/3-使用with.py)
  - [4-seek操作与练习.py](06_file_copy_regex/4-seek操作与练习.py)
  - [5-文件及目录练习.py](06_file_copy_regex/5-文件及目录练习.py)
  - [6-使用eval.py](06_file_copy_regex/6-使用eval.py)
  - [7-深copy与浅copy.py](06_file_copy_regex/7-深copy与浅copy.py)
  - [8-正则表达式.py](06_file_copy_regex/8-正则表达式.py)
  - [test1.ipynb](06_file_copy_regex/test1.ipynb)
- [06_file_copy_regex_test](06_file_copy_regex_test/)
  - [test1.py](06_file_copy_regex_test/test1.py)
  - [test2.py](06_file_copy_regex_test/test2.py)
  - [test3.py](06_file_copy_regex_test/test3.py)
  - [test4.py](06_file_copy_regex_test/test4.py)
- [07_regex_tree_sort](07_regex_tree_sort/)
  - [1-正则的函数使用.py](07_regex_tree_sort/1-正则的函数使用.py)
  - [2-正则的进阶操作.py](07_regex_tree_sort/2-正则的进阶操作.py)
  - [3-贪婪与非贪婪.py](07_regex_tree_sort/3-贪婪与非贪婪.py)
  - [4-二叉树.py](07_regex_tree_sort/4-二叉树.py)
  - [5-快速排序.py](07_regex_tree_sort/5-快速排序.py)
- [07_regex_tree_sort_test](07_regex_tree_sort_test/)
  - [heap_sort.py](07_regex_tree_sort_test/heap_sort.py)
  - [quick_sort.py](07_regex_tree_sort_test/quick_sort.py)
  - [test1.py](07_regex_tree_sort_test/test1.py)
  - [test2.py](07_regex_tree_sort_test/test2.py)
  - [test3.py](07_regex_tree_sort_test/test3.py)
- [08_regex_sorted_matplotlib_numpy](08_regex_sorted_matplotlib_numpy/)
  - [1-正则查找第二个.py](08_regex_sorted_matplotlib_numpy/1-正则查找第二个.py)
  - [2-sorted的使用.py](08_regex_sorted_matplotlib_numpy/2-sorted的使用.py)
  - [4-matplotlib.ipynb](08_regex_sorted_matplotlib_numpy/4-matplotlib.ipynb)
  - [5-numpy.ipynb](08_regex_sorted_matplotlib_numpy/5-numpy.ipynb)
- [08_regex_sorted_matplotlib_numpy_test](08_regex_sorted_matplotlib_numpy_test/)
  - [test.ipynb](08_regex_sorted_matplotlib_numpy_test/test.ipynb)
  - [test1.py](08_regex_sorted_matplotlib_numpy_test/test1.py)
  - [test2.ipynb](08_regex_sorted_matplotlib_numpy_test/test2.ipynb)
  - [test3.ipynb](08_regex_sorted_matplotlib_numpy_test/test3.ipynb)

</details>

<details>
<summary>09–10 · 数据分析</summary>

- [09_numpy](09_numpy/)
  - [1-numpy.ipynb](09_numpy/1-numpy.ipynb)
  - [2-numpy-轴之后.ipynb](09_numpy/2-numpy-轴之后.ipynb)
  - [3-numpy读取文件.ipynb](09_numpy/3-numpy读取文件.ipynb)
- [09_numpy_test](09_numpy_test/)
  - [test.ipynb](09_numpy_test/test.ipynb)
  - [test1.ipynb](09_numpy_test/test1.ipynb)
- [10_pandas](10_pandas/)
  - [1-pandas.ipynb](10_pandas/1-pandas.ipynb)
- [10_pandas_test](10_pandas_test/)
  - [test.ipynb](10_pandas_test/test.ipynb)
  - [test1.ipynb](10_pandas_test/test1.ipynb)

</details>

<details>
<summary>11–14 · 机器学习</summary>

- [11_sklearn_feature_engineering](11_sklearn_feature_engineering/)
  - [1-sklearn-case1.ipynb](11_sklearn_feature_engineering/1-sklearn-case1.ipynb)
  - [2-加载sklearn的各种自带数据集.ipynb](11_sklearn_feature_engineering/2-加载sklearn的各种自带数据集.ipynb)
  - [3-特征提取.ipynb](11_sklearn_feature_engineering/3-特征提取.ipynb)
  - [4-数值特征预处理.ipynb](11_sklearn_feature_engineering/4-数值特征预处理.ipynb)
  - [5-特征选择.ipynb](11_sklearn_feature_engineering/5-特征选择.ipynb)
- [11_sklearn_feature_engineering_test](11_sklearn_feature_engineering_test/)
  - [test.ipynb](11_sklearn_feature_engineering_test/test.ipynb)
  - [test1.ipynb](11_sklearn_feature_engineering_test/test1.ipynb)
- [12_knn_grid_search](12_knn_grid_search/)
  - [1-KNN实战Facebook数据-网格搜索.ipynb](12_knn_grid_search/1-KNN实战Facebook数据-网格搜索.ipynb)
- [12_knn_grid_search_test](12_knn_grid_search_test/)
  - [test.ipynb](12_knn_grid_search_test/test.ipynb)
- [13_bayes_tree_linear_regression](13_bayes_tree_linear_regression/)
  - [1-朴素贝叶斯实现新闻分类.ipynb](13_bayes_tree_linear_regression/1-朴素贝叶斯实现新闻分类.ipynb)
  - [2-决策树-随机森林实战.ipynb](13_bayes_tree_linear_regression/2-决策树-随机森林实战.ipynb)
  - [3-线性回归.ipynb](13_bayes_tree_linear_regression/3-线性回归.ipynb)
- [13_bayes_tree_linear_regression_test](13_bayes_tree_linear_regression_test/)
  - [test1.ipynb](13_bayes_tree_linear_regression_test/test1.ipynb)
  - [test2.ipynb](13_bayes_tree_linear_regression_test/test2.ipynb)
- [14_linear_logistic_cluster](14_linear_logistic_cluster/)
  - [1-线性回归-Lasso回归-岭回归.ipynb](14_linear_logistic_cluster/1-线性回归-Lasso回归-岭回归.ipynb)
  - [2-逻辑回归.ipynb](14_linear_logistic_cluster/2-逻辑回归.ipynb)
  - [3-聚类.ipynb](14_linear_logistic_cluster/3-聚类.ipynb)
- [14_linear_logistic_cluster_test](14_linear_logistic_cluster_test/)
  - [test1.ipynb](14_linear_logistic_cluster_test/test1.ipynb)
  - [test2.ipynb](14_linear_logistic_cluster_test/test2.ipynb)
  - [test3.ipynb](14_linear_logistic_cluster_test/test3.ipynb)

</details>

<details>
<summary>15–18 · PyTorch 基础</summary>

- [15_tensor_training](15_tensor_training/)
  - [1-张量操作与简单训练过程.ipynb](15_tensor_training/1-张量操作与简单训练过程.ipynb)
  - [新建文件夹](15_tensor_training/新建文件夹/)
    - [01-classification_model.ipynb](15_tensor_training/新建文件夹/01-classification_model.ipynb)
    - [02_classification_model_more_control.ipynb](15_tensor_training/新建文件夹/02_classification_model_more_control.ipynb)
    - [03_regression.ipynb](15_tensor_training/新建文件夹/03_regression.ipynb)
    - [04_classification_model-dnn.ipynb](15_tensor_training/新建文件夹/04_classification_model-dnn.ipynb)
- [16_dataset_dataloader](16_dataset_dataloader/)
  - [1-Dataset与DataLoader学习.ipynb](16_dataset_dataloader/1-Dataset与DataLoader学习.ipynb)
  - [新建文件夹](16_dataset_dataloader/新建文件夹/)
    - [01-classification_model.ipynb](16_dataset_dataloader/新建文件夹/01-classification_model.ipynb)
    - [学习面向对象的call.ipynb](16_dataset_dataloader/新建文件夹/学习面向对象的call.ipynb)
- [17_classification_regression_model](17_classification_regression_model/)
  - [01-classification_model.ipynb](17_classification_regression_model/01-classification_model.ipynb)
  - [02-classification_model_more_control.ipynb](17_classification_regression_model/02-classification_model_more_control.ipynb)
  - [03_regression.ipynb](17_classification_regression_model/03_regression.ipynb)
- [18_dnn_bn_selu_dropout](18_dnn_bn_selu_dropout/)
  - [04_classification_model-dnn.ipynb](18_dnn_bn_selu_dropout/04_classification_model-dnn.ipynb)
  - [05_classification_model_dnn_bn.ipynb](18_dnn_bn_selu_dropout/05_classification_model_dnn_bn.ipynb)
  - [06_classification_model-dnn_selu.ipynb](18_dnn_bn_selu_dropout/06_classification_model-dnn_selu.ipynb)
  - [07_classification_model-dnn_dropout.ipynb](18_dnn_bn_selu_dropout/07_classification_model-dnn_dropout.ipynb)

</details>

<details>
<summary>19–22 · 神经网络与计算机视觉</summary>

- [19_wide_deep_cnn](19_wide_deep_cnn/)
  - [08_regression-wide_deep.ipynb](19_wide_deep_cnn/08_regression-wide_deep.ipynb)
  - [09_regression-wide_deep_multi_input.ipynb](19_wide_deep_cnn/09_regression-wide_deep_multi_input.ipynb)
  - [10_regression-wide_deep-multi-output.ipynb](19_wide_deep_cnn/10_regression-wide_deep-multi-output.ipynb)
  - [11_regression_grid_search.ipynb](19_wide_deep_cnn/11_regression_grid_search.ipynb)
  - [12_regression_customized_loss.ipynb](19_wide_deep_cnn/12_regression_customized_loss.ipynb)
  - [13_regression_customized_layer.ipynb](19_wide_deep_cnn/13_regression_customized_layer.ipynb)
  - [14_diffs.ipynb](19_wide_deep_cnn/14_diffs.ipynb)
  - [classification_model_cnn.ipynb](19_wide_deep_cnn/classification_model_cnn.ipynb)
  - [study_conv.ipynb](19_wide_deep_cnn/study_conv.ipynb)
- [19_wide_deep_cnn_test](19_wide_deep_cnn_test/)
  - [09_regression-wide_deep_multi_input.ipynb](19_wide_deep_cnn_test/09_regression-wide_deep_multi_input.ipynb)
  - [classification_model_cnn selu.ipynb](19_wide_deep_cnn_test/classification_model_cnn%20selu.ipynb)
  - [classification_model_cnn.ipynb](19_wide_deep_cnn_test/classification_model_cnn.ipynb)
- [20_cnn_augmentation_transfer_learning](20_cnn_augmentation_transfer_learning/)
  - [04_classification_model_separable_cnn.ipynb](20_cnn_augmentation_transfer_learning/04_classification_model_separable_cnn.ipynb)
  - [05_10_monkeys_model.ipynb](20_cnn_augmentation_transfer_learning/05_10_monkeys_model.ipynb)
  - [05_10_monkeys_model_colab (1).ipynb](20_cnn_augmentation_transfer_learning/05_10_monkeys_model_colab%20%281%29.ipynb)
  - [06_10_monkeys_model_2_resnet50_finetune.ipynb](20_cnn_augmentation_transfer_learning/06_10_monkeys_model_2_resnet50_finetune.ipynb)
  - [07_cifar10_model.ipynb](20_cnn_augmentation_transfer_learning/07_cifar10_model.ipynb)
  - [07_cifar10_model_colab.ipynb](20_cnn_augmentation_transfer_learning/07_cifar10_model_colab.ipynb)
  - [图像增强.ipynb](20_cnn_augmentation_transfer_learning/图像增强.ipynb)
- [20_cnn_augmentation_transfer_learning_test](20_cnn_augmentation_transfer_learning_test/)
  - [01_FashionMinist_separable_cnn.ipynb](20_cnn_augmentation_transfer_learning_test/01_FashionMinist_separable_cnn.ipynb)
- [21_vgg_cifar10](21_vgg_cifar10/)
  - [01_vgg模型图summary使用.ipynb](21_vgg_cifar10/01_vgg模型图summary使用.ipynb)
  - [02_cifar10_vgg.ipynb](21_vgg_cifar10/02_cifar10_vgg.ipynb)
  - [02_cifar10_vgg_colab.ipynb](21_vgg_cifar10/02_cifar10_vgg_colab.ipynb)
- [22_resnet_inception_vgg](22_resnet_inception_vgg/)
  - [01_resnet模型图.ipynb](22_resnet_inception_vgg/01_resnet模型图.ipynb)
  - [04_cifar10_resnet.ipynb](22_resnet_inception_vgg/04_cifar10_resnet.ipynb)
  - [04_cifar10_resnet_colab.ipynb](22_resnet_inception_vgg/04_cifar10_resnet_colab.ipynb)
  - [05_cifar10_inceptionNet.ipynb](22_resnet_inception_vgg/05_cifar10_inceptionNet.ipynb)
  - [06_cifar10_vgg_init_w_b_colab.ipynb](22_resnet_inception_vgg/06_cifar10_vgg_init_w_b_colab.ipynb)
  - [07_cifar10_vgg_finetune_colab.ipynb](22_resnet_inception_vgg/07_cifar10_vgg_finetune_colab.ipynb)
  - [study_wb.ipynb](22_resnet_inception_vgg/study_wb.ipynb)

</details>

<details>
<summary>23–25 · 自然语言处理</summary>

- [23_embedding_rnn](23_embedding_rnn/)
  - [01_embedding_padding_pooling.ipynb](23_embedding_rnn/01_embedding_padding_pooling.ipynb)
  - [02_embedding_rnn.ipynb](23_embedding_rnn/02_embedding_rnn.ipynb)
- [24_rnn_text_generation](24_rnn_text_generation/)
  - [02_embedding_rnn.ipynb](24_rnn_text_generation/02_embedding_rnn.ipynb)
  - [03_text_generation.ipynb](24_rnn_text_generation/03_text_generation.ipynb)
- [25_lstm_text_generation_subword](25_lstm_text_generation_subword/)
  - [04_embedding_lstm.ipynb](25_lstm_text_generation_subword/04_embedding_lstm.ipynb)
  - [05_text_generation_lstm.ipynb](25_lstm_text_generation_subword/05_text_generation_lstm.ipynb)
  - [06_embedding_lstm_subword.ipynb](25_lstm_text_generation_subword/06_embedding_lstm_subword.ipynb)

</details>

<details>
<summary>26 · 大语言模型</summary>

- [26_llm_peft_glm_rope](26_llm_peft_glm_rope/)
  - [ChatGLM.ipynb](26_llm_peft_glm_rope/ChatGLM.ipynb)
  - [PEFT（Parameter_Efficient_Fine_Tuning_讲解).ipynb](26_llm_peft_glm_rope/PEFT（Parameter_Efficient_Fine_Tuning_讲解%29.ipynb)
  - [glm_4v_9b.ipynb](26_llm_peft_glm_rope/glm_4v_9b.ipynb)
  - [相对位置编码与旋转位置编码.ipynb](26_llm_peft_glm_rope/相对位置编码与旋转位置编码.ipynb)

</details>

<details>
<summary>27 · 大语言模型推理、微调与架构</summary>

- [27_chatglm3_peft_deepseek_v3](27_chatglm3_peft_deepseek_v3/)
  - [cli_demo (1).py](27_chatglm3_peft_deepseek_v3/cli_demo%20%281%29.py)
  - [PEFT（Parameter_Efficient_Fine_Tuning_讲解)-autodl (1).ipynb](27_chatglm3_peft_deepseek_v3/PEFT（Parameter_Efficient_Fine_Tuning_讲解%29-autodl%20%281%29.ipynb)
  - [DeepSeekV3_model.ipynb](27_chatglm3_peft_deepseek_v3/DeepSeekV3_model.ipynb)

</details>

<details>
<summary>28 · GLM-4 聊天应用与 DeepSeek-V3 推理</summary>

- [28_glm4_lora_deepseek_v3](28_glm4_lora_deepseek_v3/)
  - [数据预处理.py](28_glm4_lora_deepseek_v3/数据预处理.py)
  - [chat-robot-glm4-9b.py](28_glm4_lora_deepseek_v3/chat-robot-glm4-9b.py)
  - [chat_robot_glm4_lora.py](28_glm4_lora_deepseek_v3/chat_robot_glm4_lora.py)
  - [chatbot_html-master/index.html](28_glm4_lora_deepseek_v3/chatbot_html-master/index.html)
  - [DeepSeekV3/inference/DeepSeekV3_model.ipynb](28_glm4_lora_deepseek_v3/DeepSeekV3/inference/DeepSeekV3_model.ipynb)
  - [DeepSeekV3/inference/model.py](28_glm4_lora_deepseek_v3/DeepSeekV3/inference/model.py)
  - [DeepSeekV3/inference/generate.py](28_glm4_lora_deepseek_v3/DeepSeekV3/inference/generate.py)

</details>

<details>
<summary>29 · DeepSeek-R1 微调、RAG 与 CLIP</summary>

- [29_deepseek_r1_rag_clip](29_deepseek_r1_rag_clip/)
  - [unsloth_finetune_deepseek_r1_with_medical_dataset_评估_王道_(2).ipynb](29_deepseek_r1_rag_clip/unsloth_finetune_deepseek_r1_with_medical_dataset_评估_王道_%282%29.ipynb)
  - [rag/deepseek-rag.ipynb](29_deepseek_r1_rag_clip/rag/deepseek-rag.ipynb)
  - [rag/deepseek_langchain.py](29_deepseek_r1_rag_clip/rag/deepseek_langchain.py)
  - [rag/deepseek_langchain1.py](29_deepseek_r1_rag_clip/rag/deepseek_langchain1.py)
  - [rag/backup/](29_deepseek_r1_rag_clip/rag/backup/)
  - [使用clip.ipynb](29_deepseek_r1_rag_clip/使用clip.ipynb)
  - [inference/DeepSeekV3_model.ipynb](29_deepseek_r1_rag_clip/inference/DeepSeekV3_model.ipynb)
  - [inference/model.py](29_deepseek_r1_rag_clip/inference/model.py)
  - [inference/generate.py](29_deepseek_r1_rag_clip/inference/generate.py)

</details>
