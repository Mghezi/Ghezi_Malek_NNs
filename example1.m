rng('default')

[x,y]=simplefit_dataset;
x = mapminmax(x,-1,1);
Xtrain=dlarray(x',"BC");
Ytrain=dlarray(y',"BC");

N=5;
layer=[featureInputLayer(1)

    % If we want to use typical neural network
       %fullyConnectedLayer(20)

    % If we want to use proposed neural network
       MyLayer(1,20,N,@(t) t)


       
       sigmoidLayer
       fullyConnectedLayer(1)
       ];
net = dlnetwork(layer);

Ir = 0.5;
MaxE=100;

options = trainingOptions('adam', ...
    'ExecutionEnvironment','cpu', ...
    'MaxEpochs',MaxE, ...
    'InitialLearnRate',Ir,...
    'LearnRateSchedule','none',...
    'GradientThreshold',1, ...
    Plots='training-progress');

[nettrain,tr]=trainnet(Xtrain,Ytrain,net,"mse",options);
trainError = tr.TrainingHistory.Loss(MaxE);
T=forward(nettrain,Xtrain);
plot(Xtrain,Ytrain,'g',Xtrain,T,'m')
