"""Conservative synchronized Train-pair edits with reproducible parent provenance.

These are synthetic linguistic examples, never real recognition hypotheses.
No attempt is made to infer missing gloss semantics or rewrite complex scope.
"""
from collections import Counter,defaultdict
import hashlib
import json
import re

from src.common.sentence_training_data import training_examples

PEOPLE=('我','你','他','她','我们','你们','他们','她们')
DAYS=('今天','明天','昨天')
PRONOUN=re.compile('我们|你们|他们|她们|我|你|他|她')
NUM=re.compile(r'[0-9]+|[零〇一二两三四五六七八九十百千万]+')
QUANTITY=re.compile(r'(?P<number>[0-9]+|[零〇一二两三四五六七八九十]+)(?P<unit>小时|分钟|岁|点|个|条|本|杯|天|年|月|元|块)')
NUMBERS=(1,2,3,4,5,6,7,8,9,10,12,15,20,30,40,50,60)

def chinese_number(value):
    digits='零一二三四五六七八九'
    if value<10:return digits[value]
    return (digits[value//10] if value>=20 else '')+'十'+(digits[value%10] if value%10 else '')

def numeric_value(value):
    if value.isdigit():return int(value)
    if value=='两':return 2
    return next((n for n in range(1,100) if chinese_number(n)==value),None)

def _variant(parent,words,target,kind,old,new):
    gloss=' '.join(words)
    identity=json.dumps([parent['sample_id'],gloss,target,kind,old,new],ensure_ascii=False,separators=(',',':'))
    return dict(sample_id='aug:'+parent['sample_id']+':'+hashlib.sha256(identity.encode()).hexdigest()[:16],
        parent_id=parent['sample_id'],parent_gloss=parent['gloss'],parent_text=parent['target'],split='train',
        gloss=gloss,target=target,candidates=[],kind='augmented',transform=dict(kind=kind,old=old,new=new))

def simple_day_context(text,new):
    day=r'(今天|明天|昨天)'
    subject=r'(我们|你们|他们|她们|我|你|他|她)'
    city=r'(北京|上海|合肥|南京|广州|深圳)'
    plan=rf'({day}{subject}|{subject}{day})(想|要|准备|打算)?(去|到)(学校|公司|医院|超市|北京|上海|合肥)(看书|上班|工作|旅游)?[。？！!?]?'
    weather=rf'{day}({city}?天气)?(怎么样|很好|很热|很冷|晴天|阴天|下雨|下雪|会下雨|不会下雨|会下雪|不会下雪)[。？！!?]?'
    return bool(re.fullmatch(plan,text) or (re.fullmatch(weather,text) and not (new=='昨天' and '会' in text)))

def generate_variants(parent):
    words=parent['gloss'].split();text=parent['target'];result=[]
    if len(words)>20 or len(text)>40:return result
    # Exact longest-match counts avoid 我->你 rewriting 我们 as 你们 by accident.
    source_people=Counter(w for w in words if w in PEOPLE)
    text_people=Counter(PRONOUN.findall(text))
    if source_people==text_people and not any(w in text for w in ['其他','他人','他乡','自我','忘我','无我','真我','本我','敌我','你我','我行我素','尔虞我诈']):
        for old in PEOPLE:
            if old not in source_people:continue
            # Preserve singular/plural; avoid merging existing distinct entities.
            for new in PEOPLE:
                if new==old or new in source_people or old.endswith('们')!=new.endswith('们'):continue
                changed=PRONOUN.sub(lambda m:new if m.group()==old else m.group(),text)
                result.append(_variant(parent,[new if w==old else w for w in words],changed,'person',old,new))
    for old in DAYS:
        if words.count(old)==text.count(old)==1:
            for new in DAYS:
                if new!=old and new not in text and new not in words and simple_day_context(text,new):
                    result.append(_variant(parent,[new if w==old else w for w in words],text.replace(old,new),'time',old,new))
    numeric_words=[w for w in words if w.isdigit()]
    quantities=list(QUANTITY.finditer(text))
    if len(numeric_words)==len(quantities)==len(NUM.findall(text))==1:
        old=numeric_words[0];match=quantities[0];unit=match['unit']
        aligned_unit=(unit in words or (unit=='岁' and '年龄' in words)) and unit not in ('个','年')
        subject=r'(我们|你们|他们|她们|我|你|他|她)?'
        prefix=text[:match.start('number')];suffix=text[match.end('unit'):]
        if unit=='岁':
            aligned_unit=aligned_unit and bool(re.fullmatch(subject+r'(今年)?',prefix)) and bool(re.fullmatch(r'[。？！!?]?',suffix))
        elif unit!='点':
            simple_prefix=subject+r'(想要|需要|预订|准备|买了|喝了|借了|等了|睡了|走了|跑了|吃了|想|要|有|买|喝|借|订|吃|休息|等|睡|走|跑)?'
            simple_suffix=r'(咖啡|茶|水|饮料|裤子|衣服|书|笔|面包|蛋糕)?[。？！!?]?'
            aligned_unit=aligned_unit and bool(re.fullmatch(simple_prefix,prefix)) and bool(re.fullmatch(simple_suffix,suffix))
        if unit=='点':
            standalone=bool(re.fullmatch(r'(上午|下午|早上|晚上|中午)?[0-9零〇一二两三四五六七八九十]+点(钟|半|整)?[。？！!?]?',text))
            clock_context=any(t in text for t in ['上午','下午','早上','晚上','中午','几点','点钟'])
            aligned_unit=aligned_unit and (standalone or clock_context) and not re.search(r'一点[也都儿]|一点点',text)
        if re.search(r'一条龙|一本正经|一块儿',text):aligned_unit=False
        if aligned_unit and numeric_value(match['number'])==int(old) and 1<=int(old)<=99:
            for value in NUMBERS:
                if value==int(old):continue
                if unit=='点' and value>(12 if any(t in text for t in ['上午','下午','早上','晚上']) else 23):continue
                new=str(value);rendered=new if match['number'].isdigit() else ('两' if value==2 and unit!='点' else chinese_number(value))
                changed=text[:match.start('number')]+rendered+text[match.end('number'):]
                result.append(_variant(parent,[new if w==old else w for w in words],changed,'number',old,new))
    # Only simple explicit predicates. Scope, modal negation, idioms and compounds
    # are excluded; arbitrary deletion of 不 is unsafe.
    simple=re.fullmatch(r'(我们|你们|他们|她们|我|你|他|她)(今天|明天|昨天)?(不)?(想|喜欢|认识|知道|需要)([^，,；;。？！!?]+)[。]?',text)
    if simple and not re.search(r'不|没|未|无|别|勿|一直|总是|只有|只要|如果|但是|虽然|什么|哪里|怎么|谁|几|了|过|就|可以|应该|还是|或者|是否|吗|吧|呢|么|哪|何|多久|多长|[0-9一二两三四五六七八九十]',simple[5]):
        verb=simple[4]
        if words.count(verb)==1:
            index=words.index(verb)
            if simple[3]=='不' and words.count('不')==1 and index>0 and words[index-1]=='不' and text.count('不')==1:
                edited=words[:index-1]+words[index:]
                result.append(_variant(parent,edited,text[:simple.start(3)]+text[simple.end(3):],'negation','不',''))
            elif simple[3] is None and not re.search(r'不|没|未|无|别|勿',text) and '不' not in words:
                edited=words[:index]+['不']+words[index:]
                result.append(_variant(parent,edited,text[:simple.start(4)]+'不'+text[simple.start(4):],'negation','','不'))
    return result

def build_augmented_pairs(annotations,max_per_parent=6):
    if max_per_parent<=0:raise ValueError('Positive parent limit required')
    parents=training_examples(annotations)
    seen={(r['gloss'],r['target']) for r in parents};result=[]
    for parent in parents:
        groups=defaultdict(list)
        for row in generate_variants(parent):groups[row['transform']['kind']].append(row)
        count=0
        # Round robin categories avoids exhausting each parent budget on people.
        while groups and count<max_per_parent:
            for kind in ['negation','number','time','person']:
                if not groups.get(kind):continue
                row=groups[kind].pop(0);pair=(row['gloss'],row['target'])
                if pair not in seen:
                    result.append(row);seen.add(pair);count+=1
                if not groups[kind]:del groups[kind]
                if count>=max_per_parent:break
    return result

def validate_augmented_pairs(rows,annotations):
    parents={r['sample_id']:r for r in training_examples(annotations)}
    allowed={};seen=set()
    for row in rows:
        parent_id=row.get('parent_id')
        if parent_id not in parents or row.get('split')!='train':raise ValueError('Augmentation must have a unique Train parent')
        if parent_id not in allowed:
            allowed[parent_id]={r['sample_id']:r for r in generate_variants(parents[parent_id])}
        if allowed[parent_id].get(row.get('sample_id'))!=row:raise ValueError('Augmentation transform/provenance mismatch')
        pair=(row['gloss'],row['target'])
        if pair in seen:raise ValueError('Duplicate augmented pair')
        seen.add(pair)
    return rows
