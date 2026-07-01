import sys
from src.logger import logging
# import logger
def error_message_details(error,error_detail:sys):
    _,_,exc_tb=error_detail.exc_info()
    file_name=exc_tb.tb_frame.f_code.co_filename 
    error_message="Error occured in the code [{0}] and line number [{1} with the error message as [{2}]".format(file_name,exc_tb.tb_lineno,str(error))
    # file_name,exc_tb.tb_lineno,str(error) exc_tb has properties such as frame, code, file name, line number and can be studied from the excpetion handling documentation
    return error_message
    
class CustomException(Exception):
    def __init__(self,error_message,error_detail:sys):
        super().__init__(error_message) 
        self.error_message=error_message_details(error_message,error_detail=error_detail)
    def __str__(self):
        return self.error_message
    
if __name__=="__main__":
    try:
        a=1/0
    except Exception as e:
        logging.info("This is divide by zero error")
        raise CustomException(e,sys)