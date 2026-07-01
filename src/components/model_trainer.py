import os
import sys
from dataclasses import dataclass
from catboost import CatBoostRegressor
from sklearn.ensemble import(AdaBoostRegressor, GradientBoostingRegressor, RandomForestRegressor)
from sklearn.ensemble import StackingRegressor
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.metrics import r2_score
from sklearn.neighbors import KNeighborsRegressor 
from sklearn.tree import DecisionTreeRegressor
from xgboost import XGBRegressor
from src.exception import CustomException
from src.logger import logging
from src.utils import save_object 
from src.utils import evaluate_model

@dataclass
class ModelTrainerConfig:
    trained_model_file_path=os.path.join('artifacts','model.pkl')
class ModelTrainer:
    def __init__(self):
        self.model_trainer_config=ModelTrainerConfig()
    def initiate_model_trainer(self,train_array,test_array,preprocessor_path):
        try:
            logging.info("Splitting training and test data")
            X_train,y_train,X_test,y_test=(
                train_array[:,:-1],train_array[:,-1],test_array[:,:-1],test_array[:,-1]
            )
            level0_estimators = [
                                ('lr', LinearRegression()),           # Linear Regression
                                ('ridge', Ridge()),                 # Ridge Regression
                                ('lasso', Lasso()),                 # Lasso Regression
                                ('rf', RandomForestRegressor(random_state=42)) # Random Forest
                                ]
            level1_model=Ridge()
            stacking_model=StackingRegressor(estimators=level0_estimators,final_estimator=level1_model,cv=4,n_jobs=-1)
            models={
                "Random Forest": RandomForestRegressor(),
                "Decision Tree": DecisionTreeRegressor(),
                "Gradient Boosting": GradientBoostingRegressor(),
                "Linear Regression": LinearRegression(),
                "K-Neighbors Regressor": KNeighborsRegressor(),
                "XGB Regressor": XGBRegressor(),
                "CatBoosting Regressor": CatBoostRegressor(verbose=False),
                "AdaBoost Regressor": AdaBoostRegressor(),
                "Stacking Regressor": stacking_model
            }
            params={
                "Decision Tree":{
                    'criterion':['squared_error','friedman_mse','absolute_error','poisson'],
                },
                "Random Forest":{
                    'n_estimators':[8,16,32,64,128,256]
                },
                "Gradient Boosting":{
                    'learning_rate':[.1,.01,.05,.001],
                    'subsample':[0.6,0.7,0.75,0.8,0.85,0.9],
                    'n_estimators':[8,16,32,64,128,256]
                },
                "Linear Regression":{},
                "K-Neighbors Regressor":{
                    'n_neighbors':[5,7,9,11],
                    'weights':['uniform','distance']
                },
                "XGB Regressor":{
                    'learning_rate':[.1,.01,.05,.001],
                    'n_estimators':[8,16,32,64,128,256]
                },
                "CatBoosting Regressor":{
                    'depth':[6,8,10],
                    'learning_rate':[.1,.01,.05,.001],
                    'iterations':[30,50,100]
                },
                "AdaBoost Regressor":{
                    'learning_rate':[.1,.01,.05,.001],
                    'n_estimators':[8,16,32,64,128,256]
                },
                "Stacking Regressor": { 
                            'ridge__alpha': [0.1, 1.0, 10.0, 100.0],
                            'lasso__alpha': [0.001, 0.01, 0.1, 1.0],
                            'rf__n_estimators': [32, 64, 128],
                            'rf__max_depth': [5, 10, 20, None],
                            'final_estimator__alpha': [0.01, 0.1, 1.0, 10.0] 
                        }
            }
            # Now this apporach below is classic and is best, cause dictionaries are basically hash maps so they werent sorted uptill Python 3.6 but from 3.7 
            # onwards they are ordered as per insertion order so we can sort them and get best model directly.
            model_report:dict=evaluate_model(X_train=X_train,y_train=y_train,X_test=X_test,y_test=y_test,models=models,params=params)
            # best_model_score=max(sorted(model_report.values()))
            # best_model_name=list(model_report.keys())[list(model_report.values()).index(best_model_score)]
            # best_model=models[best_model_name]
            
            # Now as the dictionaries are sorted so I use this kind of modern approach, using dict.items() and then unpacking key and value using lambda function.
            # Assuming model_report = {'Linear Regression': 0.85, 'Random Forest': 0.92, 'Lasso': 0.88}

            # 1. Sort the dictionary items by value (score) in descending order
            sorted_models = sorted(model_report.items(), key=lambda item: item[1], reverse=True)
            # sorted_models becomes [('Random Forest', 0.92), ('Lasso', 0.88), ('Linear Regression', 0.85)]

            # 2. Get the name (key) of the first item in the sorted list
            best_model_name= sorted_models[0][0] 
            # best_model_name_sorted becomes 'Random Forest'

            # 3. Get the best score
            best_model_score= sorted_models[0][1]
            # best_model_score_sorted becomes 0.92
            best_model=models[best_model_name]
            if best_model_score<0.6:
                raise CustomException("No best model found with score greater than 0.6")
            logging.info(f"Best model found on both training and testing dataset")
            save_object(
                file_path=self.model_trainer_config.trained_model_file_path,
                obj=best_model
            )
            predicted=best_model.predict(X_test)
            r2_square=r2_score(y_test,predicted)
            print(sorted_models)
            return r2_square, best_model_name
        except Exception as e:
            raise CustomException(e,sys)



print("Trying git branching merging pulling")