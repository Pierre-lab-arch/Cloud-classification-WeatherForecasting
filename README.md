Forecasting bad weather in the Alps through cloud evolution

Can cirrus (Ci) and cirrostratus (Cs) seen on ski resort webcams announce a warm front in the next 48 hours? 
his project classifies clouds with a CNN and compares the detections with Météo-France data, from September 2025 to May 2026.

Sites
Weather station : 	Chamonix, Chamrousse, Alpe d'Huez	 
Webcam : Aiguille du Midi,Chamrousse, Alpe d'Huez	 


Run the notebooks in this order.

Step	Notebook	Role
1	[Webcam_scrapping]*.ipynb	Download Skaping images (08:00–18:00, every 2 h)
2	[Image_processing]Webcam_Data.ipynb	Keep the top 30% of each image (*_haut.jpg)
3	[Machine_Learning]Cloud_Detection_Model.ipynb	Train the CNN, save CloudNet.keras
4	[Machine_Learning]Displaymodel-WebCamData.ipynb	Classify the webcam crops, write one CSV per site
5	[Data_analysis] Cirrus and meteo_EN.ipynb	Detect events and warm fronts, run statistics

Displaymodel.ipynb and DisplayModel_Singleimage.ipynb check predictions visually. [Rendu_graphique] carte_alpes.ipynb draws the site map.

Setup
bash
pip install tensorflow numpy pandas matplotlib pillow requests folium jupyter

Images, datasets and trained models are not in the repository. You need to:

download the CCSN dataset (see Zhang et al.) into CCSN/processed/<class>/;
set the webcam, START_DATE and END_DATE in the scraping and processing notebooks;
move the CSV files produced in step 4 to Results/.

Weather files (hourly, from donneesmeteo.fr) are in Meteorological_data/.

Only download webcam images if you are allowed to (publisher permission or terms of use).

Author

Pierre Crozier
