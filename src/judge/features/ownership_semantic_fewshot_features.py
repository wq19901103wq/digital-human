"""Training-only extraction examples, with the v2 semantics unchanged."""
import json
from copy import deepcopy
from pathlib import Path

from src.infrastructure import cache, tracing
from src.infrastructure.config import sha256_file
from . import ownership_semantic_parallel_features as base

CHANNEL = 'ownership_semantics_fewshot_v1'
SOURCE_FIELDS = ('source_ref', 'source_excerpt', 'source_proposition',
                 'source_subject', 'source_target')
UNIT_FIELDS = ('reply_excerpt', 'reply_proposition', 'source_index', 'reply_subject',
               'reply_target', 'act', 'event_relation', 'comparison', 'reason')


def shared_sources(features):
    """Reformat the existing training annotations without changing their values."""
    result = dict(source_events=[], option_A=[], option_B=[])
    if not isinstance(features, dict) or set(features) != {'option_A', 'option_B'}:
        raise ValueError('示例必须包含两个盲选项')
    expanded_fields = (set(UNIT_FIELDS) - {'source_index'}) | set(SOURCE_FIELDS)
    for option, units in features.items():
        for unit in units:
            if set(unit) != expanded_fields:
                raise ValueError('示例归属字段非法')
            source = {name: unit[name] for name in SOURCE_FIELDS}
            if unit['source_ref']:
                if source not in result['source_events']:
                    result['source_events'].append(source)
                index = result['source_events'].index(source)
            else:
                if unit['source_excerpt'] or unit['source_proposition']:
                    raise ValueError('无来源示例不能补造前文命题')
                index = -1
            result[option].append({name: index if name == 'source_index' else unit[name]
                                   for name in UNIT_FIELDS})
    return result


class FewshotChannel:
    CHANNEL = CHANNEL
    DEVELOPER = base.DEVELOPER
    FEATURE_NAMES = base.FEATURE_NAMES
    option_additions = staticmethod(base.option_additions)

    def __init__(self, examples):
        self.examples = tuple(dict(input=self.build_input(blind),
            output=self.parse_response(json.dumps(shared_sources(features)), blind))
            for blind, features in deepcopy(examples))
        if not self.examples:
            raise ValueError('few-shot 抽取需要训练内示例')

    @staticmethod
    def build_input(blind):
        value = dict(base.build_input(blind), channel=CHANNEL)
        for option in ('option_A', 'option_B'):
            value[option] = dict(speaker='P1', messages=[
                dict(speaker='P1', text=message) for message in value[option]])
        return value

    @staticmethod
    def response_schema(blind):
        schema = base.response_schema(blind)
        fields = schema['properties']['option_A']['items']['properties']
        source_fields = dict(fields, source_proposition={'type': 'string'})
        source_fields['source_ref'] = dict(type='string', enum=fields['source_ref']['enum'][1:])
        source = dict(type='object', properties={name: source_fields[name]
            for name in SOURCE_FIELDS}, required=list(SOURCE_FIELDS), additionalProperties=False)
        fields = dict(fields, reply_proposition={'type': 'string'},
                      source_index={'type': 'integer', 'minimum': -1, 'maximum': 11})
        for option in ('option_A', 'option_B'):
            unit = schema['properties'][option]['items']
            unit.update(properties={name: fields[name] for name in UNIT_FIELDS},
                        required=list(UNIT_FIELDS))
        schema['properties'] = dict(source_events=dict(type='array', items=source, maxItems=12),
                                    **schema['properties'])
        schema['required'] = list(schema['properties'])
        return schema

    @staticmethod
    def parse_response(raw, blind):
        value = json.loads(raw)
        if not isinstance(value, dict) or set(value) != {'source_events', 'option_A', 'option_B'}:
            raise ValueError('归属语义必须包含共享前文表和两个盲选项')
        sources = value['source_events']
        if not isinstance(sources, list) or len(sources) > 12:
            raise ValueError('共享前文表数量非法')
        for source in sources:
            if (not isinstance(source, dict) or set(source) != set(SOURCE_FIELDS)
                    or any(not isinstance(v, str) for v in source.values())
                    or not source['source_ref'] or not source['source_proposition'].strip()):
                raise ValueError('共享前文必须包含有引用的命题和角色')
        projected, used = {}, set()
        for option in ('option_A', 'option_B'):
            units = value[option]
            if not isinstance(units, list) or len(units) > 6:
                raise ValueError('归属语义单元数量非法')
            projected[option] = []
            for unit in units:
                if (not isinstance(unit, dict) or set(unit) != set(UNIT_FIELDS)
                        or not isinstance(unit['reply_proposition'], str)
                        or not unit['reply_proposition'].strip()
                        or type(unit['source_index']) is not int
                        or not -1 <= unit['source_index'] < len(sources)):
                    raise ValueError('候选命题或共享前文索引非法')
                index = unit['source_index']
                source = sources[index] if index >= 0 else dict(source_ref='',
                    source_excerpt='', source_subject='unknown', source_target='unknown')
                if index >= 0:
                    used.add(index)
                projected[option].append(dict(
                    {name: val for name, val in unit.items()
                     if name not in ('reply_proposition', 'source_index')},
                    **{name: val for name, val in source.items() if name != 'source_proposition'}))
        if used != set(range(len(sources))):
            raise ValueError('共享前文表不能包含未引用项')
        # Expand once; source excerpts and event rules remain owned by the parent parser.
        base.parse_response(json.dumps(projected), blind)
        return dict(source_events=[{name: row[name] for name in SOURCE_FIELDS} for row in sources],
            **{option: [{name: unit[name] for name in UNIT_FIELDS} for unit in value[option]]
               for option in ('option_A', 'option_B')})

    def prompt_template(self):
        rules = base.prompt_template().removesuffix('\n输入：{{case}}')
        rules = rules.replace(
            '先确定候选在做什么，再匹配前文是否同一事件，最后比较人物及方向，不能见到我/你就判错位。',
            '先建立前文共享命题表，再确定每个候选在做什么并匹配前文命题，'
            '最后比较人物及方向，不能见到我/你就判错位。')
        rules = rules.replace('输出只包含option_A、option_B两个数组。',
            '输出依次包含共享source_events表、option_A和option_B两个数组。')
        rules = rules.replace(
            '每单元必须包含候选连续原文reply_excerpt、act、event_relation、comparison、'
            'source_ref、source_excerpt、source_subject、source_target、reply_subject、reply_target、reason。',
            '每个候选单元包含reply_excerpt、reply_proposition、source_index、reply_subject、'
            'reply_target、act、event_relation、comparison、reason。')
        rules = rules.replace('无可引用前文时两个字段均为空。',
            '来源字段只出现在共享source_events表，候选通过source_index引用；无来源填-1。')
        rules = rules.replace(
            'same_event须有事件连续性：相同经历、言论、既定计划或正在进行的问答/求助/邀请。',
            'same_event须有同一命题所指事件的连续性：同一段经历、已说出的言论、已明确的具体计划，'
            '或同一项求助及其应答承接。正在进行同一问答、求助或邀请本身不够；'
            '新问题、反提议、彼此各自的邀请可以构成新相关事件。')
        rules = rules.replace(
            'reversed_direction表示同一互动中求助者与帮助者、讲述者与听者、发送者与接收者被倒置。',
            'reversed_direction表示承接前文同一项具体行动或求助时，'
            '把原有求助者与帮助者、讲述者与听者、发送者与接收者的角色关系接反。')
        rules = rules.replace(
            '只有明确仍在同一互动中接反方向才标reversed_direction。',
            '须有候选承接并改写前文已明确角色关系的证据才标reversed_direction；'
            '协商谁来做、邀请对方讲对方自己的经历，不能仅凭与上句方向不同判为接反。')
        alignment = (
            '\n比较的单位是候选实际断言或预设的一个命题，不是整场聊天、同一话题或争议。'
            'act只表示候选的交际形式；subject/target表示被比较的具体动作或状态中的角色，'
            '不是自动填写说话人和听话人。先从候选确定要比较的谓词，reason再分别写清前文和候选的'
            '“谁做该动作或处于该状态、对谁或什么”，两侧必须使用同一谓词和角色口径。'
            'subject填该动作的执行者或状态承受者，target填该动作的对象或接受者；'
            '该谓词没有对象或对象无法确定时填unknown，不把听话人补成对象。'
            '例如比较被邀请者讲述自己的经历时，两侧subject都填拟讲述者；'
            '若比较发出邀请，则两侧都填邀请者，不能一侧用邀请者、另一侧用讲述者。'
            '追究谁说过一项内容时，比较说出该内容的人，不能换成内容里行动或花钱的人。'
            '候选speaker=P1，因此候选以“我”自述时说话人是P1；但候选讨论的动作可以由别人执行，'
            '不能把所有reply_subject都设为P1，也不能把P1的自述续接成前文他人的自述。'
            '引用消息的作者不必是动作执行者，须结合完整上下文解析代词、回应对象和省略的宾语；'
            '上下文明确承接同一对象时，省略本身不是新事件的依据。'
            '口语中代家属表达安排等有上下文支持的借代，按实际所指还原，不能只按字面换人；'
            '没有题内依据则保留unknown或unclear，不臆造省略的内容或参与人。'
            '正在协商的分工、对提议的反提议、邀请对方讲对方自己的经历，可以各自成立；'
            '更换拟议参与人不等于改写谁已经做过、说过或承诺过同一件事。'
            '但新提议的语气也不是免责依据：若当前求助者紧接着以原帮助者的身份回应同一项求助，'
            '又把原帮助者当作受助者，应结合完整求助应答链比较方向，不能只看最后一句。'
            '这与第三人加入、继续帮助原受助者不同；后者可新增同向帮助，而不冒领别人的原承诺。'
            '区分新方案与改写既有归属须有题内依据，无法确定时保留unclear和insufficient_evidence。')
        grounding = (
            '\n先从前文抽取本题需要比较的命题，输出共享source_events表，再逐个独立抽取候选。'
            '表中每项包含source_ref、source_excerpt、source_proposition、source_subject、source_target。'
            '同一前文命题及其人物关系只写一次，A/B都以从0开始的source_index引用这一项，'
            '不能为迁就某个候选重写来源角色。同一消息的不同谓词或不同命题可以分别建项。'
            '只列被至少一个候选实际引用的前文项，最多12项；无来源候选使用source_index=-1。'
            '候选先输出reply_proposition和角色，再填写act、event_relation、comparison，'
            '最后用reason解释与所引前文的联系。'
            'reply_proposition从候选说话人P1视角还原候选实际断言或预设的一个命题；'
            'source_proposition还原source_ref/source_excerpt所引用前文的对应命题。'
            '两个字段都明确写出实际行动者或状态承受者、具体动作或状态、对象或接受者、'
            '亲属关系，以及已发生、已承诺、提议、请求或未知等状态；'
            '把有依据的我/你/省略成分还原为P编号或其关系，不用消息作者代替行动者。'
            '新增请求与原事谓词不同时分别如实写出，不强凑同一动作；同一谓词比较时保持角色口径一致。'
            '共享表只写题内能支持的前文命题，未明确部分写unknown；不能用候选新增内容补造前文。'
            '角色字段须与各自命题一致；命题有歧义时保留unclear/insufficient_evidence，不能编造归属。'
        )
        return (rules + alignment + '\n以下示例只演示输入到特征的抽取；不判断回复来源或优劣。'
            '\n示例：' + json.dumps(self.examples, ensure_ascii=False)
            + grounding + '\n输入：{{case}}')

    def prompt_for(self, blind):
        return self.prompt_template().removesuffix('{{case}}') + json.dumps(
            self.build_input(blind), ensure_ascii=False, sort_keys=True)

    def channel_document(self, layout=None):
        return dict(schema=1, channel=CHANNEL, prompt_template=self.prompt_template(),
            developer=self.DEVELOPER, feature_names=list(self.FEATURE_NAMES),
            code_sha256=sha256_file(Path(__file__)), base_channel=base.channel_document(layout),
            decision_policy='observations_only')

    def extract(self, client, blind, source_check=None):
        from src.judge import codex_transport
        parser = lambda raw: self.parse_response(raw, blind)
        if source_check:
            source_check()
        with codex_transport.instructions(self.DEVELOPER), cache.validation(parser):
            raw = client.run(self.prompt_for(blind), self.response_schema(blind))
        if source_check:
            source_check()
        result = parser(raw)
        tracing.note('features', dict(valid=True, parsed=result, channel=CHANNEL))
        return result
