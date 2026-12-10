"""fewshot 包：新代码的唯一 few-shot 检索实现（见 docs/superpowers/specs/2026-10-03-retrieval-modularization-design.md）。

结构：prepare（一次性 PreparedPool）/ query（逐题输入包）/
recall_engines（逐题资格与词项特征引擎）/ rank（逐题纯函数打分）/
session（RecallSession 逐题会话 + open_session 工厂）；
features / crosses / boosting（现用示例评分）；training（离线学习）。
"""
from .prepare import PreparedPool
from .query import QueryContext
from .rank import _chat_id, _terms
from .recall_engines import InMemoryRecallEngine, RecallEngine, SqliteIndexedRecallEngine
from .session import RecallSession, open_session

__all__ = ['PreparedPool', 'QueryContext', 'RecallEngine', 'RecallSession',
           'InMemoryRecallEngine', 'SqliteIndexedRecallEngine', 'open_session',
           '_chat_id', '_terms']


def __getattr__(name):
    if name == 'logistic':
        from .training import logistic
        return logistic
    raise AttributeError(f'module {__name__!r} has no attribute {name!r}')
