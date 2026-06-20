import kagglehub
import pandas as pd
import os
import numpy as np


path = kagglehub.dataset_download("aiexplorer77/digital-burnout-and-productivity-analytics")
#print(os.listdir(path))
file_path = os.path.join(path, "digital_burnout_productivity_dataset_5M.csv")
df=pd.read_csv(file_path)
# print(df.shape,df.columns)
# print(df.head())
# print(df.info())
# print(df.isnull().sum())
#print(f'{df['productivity_score']} et {df['productivity_category']}')
def map_prod_score_to_binary_classif(score):
    target=(score>=60).astype(int)
    return target
df['attention_ok']=map_prod_score_to_binary_classif(df['productivity_score'])
print(f'percentage of 1s is {df['attention_ok'].sum()/len(df["attention_ok"])*100}')
#drop useless features

df=df.drop(columns=['user_id',
                 'burnout_risk',
                 'mental_state',
                 'productivity_score',
                 'productivity_category',
                 'emotional_exhaustion',
                 'sleep_quality'
                ])

#fill nulls
df['social_media_hours'] = df['social_media_hours'].fillna(
    df['social_media_hours'].median()
)

df['sleep_hours'] = df['sleep_hours'].fillna(
    df['sleep_hours'].median()
)

df['motivation_level'] = df['motivation_level'].fillna(
    df['motivation_level'].median()
)

df['deep_work_hours'] = df['deep_work_hours'].fillna(0)


#encode features
# unique_values_occupation=set(df['occupation'])
# unique_values_work_mode=set(df['work_mode'])
# unique_values_device_usage_type=set(df['device_usage_type'])

# df['occupation'] = df['occupation'].map({'Freelancer':1,
#                                        'Software Engineer':2,
#                                        'Student':3,
#                                        'Designer':4,
#                                        'Manager':5,
#                                        'Content Creator':6,
#                                        'Analyst':7})
# df['work_mode'] = df['work_mode'].map({'Hybrid':1,
#                                     'Remote':2,
#                                     'Office':3})
# df['device_usage_type'] = df['device_usage_type'].map({'Balanced':1,
#                                                     'Entertainment-Centric':2,
#                                                     'Work-Centric':3})
df = pd.get_dummies(
    df,
    columns=['occupation', 'work_mode', 'device_usage_type'],
    drop_first=True
)

#feature engineering
df['digital_overload_score']=df['social_media_hours'] +df['doomscrolling_duration'] +df['daily_screen_time']
df['focus_ratio']=df['focus_sessions'] /(df['focus_sessions']+ df['distraction_frequency']+1)

df=df.drop(columns=['social_media_hours',
                    'doomscrolling_duration',
                    'daily_screen_time'
                ])
X = df.drop('attention_ok', axis=1)
y = df['attention_ok']
print(X.shape)
print(df.isnull().sum().sum())