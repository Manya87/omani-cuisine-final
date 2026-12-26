"""Print simple Google Colab steps for training using the included project."""
print('1. Upload this project ZIP to Google Colab Files.')
print('2. Run: !unzip -o Omani_Cuisine_AI_Project.zip')
print('3. Run: !pip install -r requirements.txt')
print('4. Run: !python collect_images.py')
print('5. Review candidate images and copy valid ones into dataset/veg/<dish_name>/ or dataset/non_veg/<dish_name>/')
print('6. Run: !python train.py')
print('7. The trained model and report are saved under results/.')
print('8. On a compatible machine, run: streamlit run app.py')
