# Knn Implementation 
the knn implementation in python is made with sckit learn model 

## Definition 
the knn algortihm is an algorthm that caculates the distance of the sample data points we calculate the distance with the other sample points and test it.

## Example

- we alway start by gettig an preparing the data with pandas 

```python
data = {
    'packet_size':[200,450,300,700, 120, 1000, 150, 400, 800, 130],
    'connecion_time': [30,50,25,80,10,100,15,45,90,12],
    'malicious': [0,0,0,1,0,1,0,0,1,0]
    
}
df = pd.DataFrame(data)
print(df)
# to get the table and here is what we found 

```
```bash 
   packet_size  connecion_time  malicious
0          200              30          0
1          450              50          0
2          300              25          0
3          700              80          1
4          120              10          0
5         1000             100          1
6          150              15          0
7          400              45          0
8          800              90          1
9          130              12          0
```
- next we do this we do tari_test_split we do a split of the data with based on a value for training and for testing 
```python

X = df[['packet_size', 'connecion_time']]
y = df['malicious']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

```
- in this example we use the test size to 30% of the overall data 
- the random state is the state that holds the spliting i a predictable way because the data will always randomize every data.

- next we standrize the traiding data with the normal function to get them between 0 and 1.

```python
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)
```

- in here we are standerized them based on the first mean and standard deviation from the first **fit_transform()**.
 

- next 
```python 
for k in [1,3,5]:
    model = KNeighborsClassifier(n_neighbors=k, metric='manhattan')
    model.fit(X_train_scaled, y_train)
    y_pred = model.predict(X_test_scaled)
    mae = mean_absolute_error(y_test, y_pred)
    print(f'K={k}, Mean Absolute Error: {mae:.2f}')
```
